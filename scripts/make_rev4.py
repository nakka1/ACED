"""Numbers, tables and figures of the fourth revision: pre-specified confirmation, full deployment stack,
regime map, narrowband-memory case study and the tuning of the deployable configuration.

Writes paper/numbers_rev4.tex (macros \\nq...), paper/table_{confirm,stack,nb,tuning,mapfull}.tex and
paper/figures/fig_map.pdf.  Usage: python scripts/make_rev4.py
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
from make_rev2 import boot, pooled_vd  # noqa: E402

RES, PAP = ROOT / "results", ROOT / "paper"
M: dict[str, str] = {}
DELTA = 0.10
NUMW = {0: "Zero", 1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "Seven", 8: "Eight",
        9: "Nine"}


def load(name):
    f = RES / name
    return json.loads(f.read_text()) if f.exists() else None


def pct(x, nd=1):
    return "--" if x is None or not np.isfinite(x) else f"{100 * x:.{nd}f}\\%"


def ab(x, nd=1):
    return "--" if x is None or not np.isfinite(x) else f"{100 * x:.{nd}f}"


def pv(p):
    if p is None or not np.isfinite(p):
        return "--"
    if p < 1e-4:
        e = int(np.floor(np.log10(p)))
        return f"\\ensuremath{{<10^{{{e + 1}}}}}"
    return f"{p:.4f}" if p < 0.01 else f"{p:.3f}"


def bold_v(v, txt=None):
    t = txt if txt is not None else f"{100 * v:.1f}"
    return r"\textbf{" + t + "}" if np.isfinite(v) and v > DELTA else t


def holm(ps):
    ps = np.asarray(ps, float)
    o = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for i, k in enumerate(o):
        run = max(run, (len(ps) - i) * ps[k])
        adj[k] = min(1.0, run)
    return adj


# --------------------------------------------------------------------------- deploy tuning (development seeds)
TUNE_SET = [("stress", 0.95), ("stress x1.5", 0.95), ("real", 0.95), ("real", 0.97), ("real x1.5", 0.97)]
TUNE_SET_TEX = {("stress", 0.95): "stress, 0.95", ("stress x1.5", 0.95): r"stress $\times1.5$, 0.95",
                ("real", 0.95): "weak, 0.95", ("real", 0.97): "weak, 0.97",
                ("real x1.5", 0.97): r"weak $\times1.5$, 0.97"}


def tuning():
    rows = load("deploy_tuning.json")
    if not rows:
        return
    g = defaultdict(list)
    for r in rows:
        g[(r["setting"], r["F"], r["policy"])].append(r)
    pols = ["Oracle", "Oracle true", "ACED", "D1 lcb1+abst+cov5+cert-detect2", "D2 lcb1+abst+cov20+cert-detect2",
            "D3 abst+cov5+cert-detect2"] + [f"DR m{m} f{f}" for m in (0.01, 0.02, 0.03) for f in (0.9, 0.97)]
    tex = {"Oracle": "Oracle (nominal device)", "Oracle true": "Oracle (true device)", "ACED": r"\ACED{}",
           "D1 lcb1+abst+cov5+cert-detect2": r"LCB, abst., cov.\,1/5, cert.\ (\ACED{}-deploy)",
           "D2 lcb1+abst+cov20+cert-detect2": r"LCB, abst., cov.\,1/20, cert.",
           "D3 abst+cov5+cert-detect2": r"abst., cov.\,1/5, cert."}
    lines = []
    for p in pols:
        name = tex.get(p) or (r"depth rule, margin " + p.split()[1][1:] + ", forget " + p.split()[2][1:])
        cells = []
        for s in TUNE_SET:
            rr = g.get((s[0], s[1], p), [])
            if not rr:
                cells.append("--")
                continue
            gp, v = np.mean([r["goodput"] for r in rr]), np.mean([r["violation"] for r in rr])
            cells.append(f"{100 * gp:.1f}/{bold_v(v)}")
        lines.append(name + " & " + " & ".join(cells) + r" \\")
    (PAP / "table_tuning.tex").write_text("\n".join(lines) + "\n")
    print("tuning: ok")


# --------------------------------------------------------------------------- pre-specified confirmation
CONF_POLS = ["Oracle", "ACED", "ACED-deploy", "Tomography 2% + heralds", "Depth rule (tomography 2%)",
             "Depth rule, all frames", "Raw (R=0)", "DEJMPS R=1", "DEJMPS R=2", "DEJMPS R=3"]
CONF_TEX = {"Oracle": "Oracle", "ACED": r"\ACED{}", "ACED-deploy": r"\ACED{}-deploy",
            "Tomography 2% + heralds": r"Tomography (6 pairs) + heralds", "Depth rule (tomography 2%)": "Depth rule",
            "Depth rule, all frames": r"Depth rule, all frames$^\dagger$", "Raw (R=0)": r"Raw delivery ($R=0$)$^\dagger$",
            "DEJMPS R=1": r"DEJMPS, $R=1^\dagger$", "DEJMPS R=2": "DEJMPS, $R=2$", "DEJMPS R=3": "DEJMPS, $R=3$"}
CONF_W = {"Oracle": "Orc", "ACED": "Aced", "ACED-deploy": "Dep", "Tomography 2% + heralds": "TomoH",
          "Depth rule (tomography 2%)": "Dr", "Depth rule, all frames": "DrAll", "Raw (R=0)": "Raw",
          "DEJMPS R=1": "DejOne", "DEJMPS R=2": "DejTwo", "DEJMPS R=3": "DejThree"}
FIXED_CONF = ("Raw (R=0)", "DEJMPS R=1", "DEJMPS R=2", "DEJMPS R=3")


def cluster_boot(by_seed_vals, stat=np.mean, n=4000, seed=0, q=(2.5, 97.5)):
    """Bootstrap over seeds (clusters): by_seed_vals is a list of per-seed arrays; stat applied to the concatenation."""
    rng = np.random.default_rng(seed)
    k = len(by_seed_vals)
    out = []
    for _ in range(n):
        idx = rng.integers(0, k, k)
        out.append(stat(np.concatenate([by_seed_vals[i] for i in idx])))
    return float(stat(np.concatenate(by_seed_vals))), float(np.percentile(out, q[0])), float(np.percentile(out, q[1]))
CELLS = [("stress", 0.95), ("stress", 0.97), ("realistic", 0.95), ("realistic", 0.97)]
CELL_W = {("stress", 0.95): "StrFive", ("stress", 0.97): "StrSeven", ("realistic", 0.95): "RealFive",
          ("realistic", 0.97): "RealSeven"}


def boot_p_below(v, mu0=DELTA, n=10000, seed=0):
    """One-sided bootstrap p-value for H0: mean >= mu0 (recentred to mu0)."""
    v = np.asarray(v, float)
    rng = np.random.default_rng(seed)
    b = (v - v.mean() + mu0)[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return float((np.sum(b <= v.mean()) + 1) / (n + 1)), float(np.percentile(
        v[rng.integers(0, len(v), (n, len(v)))].mean(1), 95))


def confirm():
    rows = load("confirm_main.json")
    if not rows:
        print("confirm: no data")
        return
    rows = rows + (load("confirm_extra.json") or [])
    key = lambda r: (r["scenario"], r["seed"])  # noqa: E731
    tests, labels = [], []
    clust_tests, bestcmp, tost = [], [], []
    T = {}
    for cell in CELLS:
        rs = [r for r in rows if r["regime"] == cell[0] and abs(r["F_target"] - cell[1]) < 1e-9]
        by = defaultdict(dict)
        for r in rs:
            by[r["policy"]][key(r)] = r
        orc = by["Oracle"]
        cw = CELL_W[cell]
        M[f"Conf{cw}Units"] = str(len(orc))
        for p in CONF_POLS:
            d = by.get(p, {})
            ks = [k for k in d if k in orc]
            if not ks:
                continue
            gp = np.array([d[k]["goodput"] for k in ks])
            og = np.array([orc[k]["goodput"] for k in ks])
            e = {"abs": boot(gp, seed=1), "viol": boot([d[k]["violation"] for k in ks], seed=2),
                 "ratio": float(gp.sum() / og.sum()) if og.sum() > 0 else np.nan,
                 "ratio_ci": boot(gp / np.where(og > 0, og, np.nan), seed=3),
                 "vd": pooled_vd([d[k] for k in ks]), "abst": float(np.mean([d[k]["abstain"] for k in ks])),
                 "vmax": float(max(d[k]["violation"] for k in ks)),
                 "short": float(np.nanmean([d[k].get("shortfall_mean", np.nan) for k in ks])),
                 "vpair": float(sum(d[k]["pairs_bad"] for k in ks) / max(sum(d[k]["pairs_out"] for k in ks), 1))}
            T[(cell, p)] = e
            w = f"Conf{cw}{CONF_W[p]}"
            M[w + "Abs"] = ab(e["abs"][0])
            M[w + "Ratio"] = pct(e["ratio"], 0)
            M[w + "Viol"] = pct(e["viol"][0])
            M[w + "ViolCI"] = f"{100 * e['viol'][1]:.1f}--{100 * e['viol'][2]:.1f}\\%"
            M[w + "ViolDeliv"] = pct(e["vd"])
            M[w + "ViolMax"] = pct(e["vmax"], 0)
            M[w + "Abst"] = pct(e["abst"])
            M[w + "ViolPair"] = pct(e["vpair"])
            M[w + "Short"] = f"{1000 * e['short']:.1f}" if np.isfinite(e["short"]) else "--"
        dep = by["ACED-deploy"]
        ks = [k for k in dep if k in orc]
        v = np.array([dep[k]["violation"] for k in ks])
        p1, ub = boot_p_below(v, seed=11)
        tests.append(p1)
        labels.append(("H1", cell))
        M[f"Conf{cw}DepViolUB"] = pct(ub)
        dr = by["Depth rule (tomography 2%)"]
        ks2 = [k for k in ks if k in dr]
        diff = np.array([dep[k]["goodput"] - dr[k]["goodput"] for k in ks2])
        p2 = float(stats.wilcoxon(diff, alternative="greater").pvalue) if np.any(diff != 0) else 1.0
        tests.append(p2)
        labels.append(("H2", cell))
        ci = boot(diff / np.array([max(orc[k]["goodput"], 1e-12) for k in ks2]), seed=12)
        M[f"Conf{cw}DepVsDr"] = f"{100 * np.mean(diff):+.1f}"
        M[f"Conf{cw}DepVsDrWins"] = f"{int(np.sum(diff > 0))}"
        # secondary paired comparisons (descriptive)
        for other, nm in (("ACED", "Aced"), ("Tomography 2% + heralds", "TomoH")):
            o = by[other]
            kk = [k for k in ks if k in o]
            dd = np.array([dep[k]["goodput"] - o[k]["goodput"] for k in kk])
            c = boot(dd, seed=13)
            M[f"Conf{cw}DepVs{nm}"] = f"{100 * c[0]:+.1f}"
            M[f"Conf{cw}DepVs{nm}CI"] = f"{100 * c[1]:+.1f} to {100 * c[2]:+.1f}"
        a, o = by["ACED"], by["Tomography 2% + heralds"]
        kk = [k for k in a if k in o]
        c = boot([a[k]["goodput"] - o[k]["goodput"] for k in kk], seed=14)
        M[f"Conf{cw}AcedVsTomoH"] = f"{100 * c[0]:+.1f}"
        M[f"Conf{cw}AcedVsTomoHCI"] = f"{100 * c[1]:+.1f} to {100 * c[2]:+.1f}"
        seeds = sorted({k[1] for k in orc})
        # sensitivity: runs with the same seed share link randomness across scenarios -> one unit per seed
        dseed = np.array([np.mean([dep[k]["goodput"] - dr[k]["goodput"] for k in ks2 if k[1] == sd]) for sd in seeds])
        p2c = float(stats.wilcoxon(dseed, alternative="greater").pvalue) if np.any(dseed != 0) else 1.0
        clust_tests.append(p2c)
        vseed = [np.array([dep[k]["violation"] for k in ks if k[1] == sd]) for sd in seeds]
        c1 = cluster_boot(vseed, seed=15, q=(5, 95))
        M[f"Conf{cw}DepViolUBClust"] = pct(c1[2])
        M[f"Conf{cw}HTwoClustRaw"] = pv(p2c)
        M[f"Conf{cw}DepVsDrSeedWins"] = str(int(np.sum(dseed > 0)))
        # best fixed schedule in hindsight on the same runs (pooled goodput, within the budget if any is)
        fx = []
        for f in FIXED_CONF:
            d = by.get(f, {})
            if d:
                fx.append((np.mean([d[k]["violation"] for k in d]) <= DELTA, sum(d[k]["goodput"] for k in d), f))
        safe = [x for x in fx if x[0]]
        best = max(safe or fx, key=lambda x: x[1])
        bf = by[best[2]]
        M[f"Conf{cw}BestName"] = {"Raw (R=0)": "raw delivery", "DEJMPS R=1": "one DEJMPS round",
                                  "DEJMPS R=2": "two DEJMPS rounds", "DEJMPS R=3": "three DEJMPS rounds"}[best[2]]
        M[f"Conf{cw}BestAbs"] = ab(np.mean([bf[k]["goodput"] for k in bf]))
        M[f"Conf{cw}BestSafe"] = "" if best[0] else r"$^\ast$"
        for pol, nm in (("ACED-deploy", "Dep"), ("ACED", "Aced")):
            d = by[pol]
            vals = [np.array([d[k]["goodput"] - bf[k]["goodput"] for k in d if k in bf and k[1] == sd]) for sd in seeds]
            c = cluster_boot(vals, seed=16)
            M[f"Conf{cw}{nm}VsBest"] = f"{100 * c[0]:+.1f}"
            M[f"Conf{cw}{nm}VsBestCI"] = f"{100 * c[1]:+.1f} to {100 * c[2]:+.1f}"
            bestcmp.append({"cell": cell, "policy": pol, "best": best[2], "diff": c})
        # equivalence (TOST, post hoc margin: 5 points of the oracle's pooled goodput) ACED vs the 6-pair hybrid
        om = np.mean([orc[k]["goodput"] for k in orc])
        vals = [np.array([(a[k]["goodput"] - o[k]["goodput"]) / om for k in kk if k[1] == sd]) for sd in seeds]
        c = cluster_boot(vals, seed=17, q=(5, 95))
        M[f"Conf{cw}TostCI"] = f"{100 * c[1]:+.1f} to {100 * c[2]:+.1f}"
        M[f"Conf{cw}TostEquiv"] = "yes" if (c[1] > -0.05 and c[2] < 0.05) else "no"
        tost.append(c[1] > -0.05 and c[2] < 0.05)
    adj = holm(tests)
    res = []
    for (h, cell), p, pa in zip(labels, tests, adj):
        hw = {"H1": "HOne", "H2": "HTwo"}[h]
        M[f"Conf{CELL_W[cell]}{hw}P"] = pv(pa)
        M[f"Conf{CELL_W[cell]}{hw}Raw"] = pv(p)
        res.append({"hyp": h, "cell": cell, "p_raw": p, "p_holm": float(pa), "reject": bool(pa < 0.05)})
    # Holm over the eight tests with H2 replaced by its seed-clustered version (sensitivity analysis)
    alt = [p if h == "H1" else clust_tests[i // 2] for i, ((h, _), p) in enumerate(zip(labels, tests))]
    adj2 = holm(alt)
    for (h, cell), pa in zip(labels, adj2):
        if h == "H2":
            M[f"Conf{CELL_W[cell]}HTwoClustP"] = pv(pa)
            res.append({"hyp": "H2 (seed-clustered, sensitivity)", "cell": cell, "p_holm": float(pa),
                        "reject": bool(pa < 0.05)})
    M["ConfHTwoClustRejected"] = NUMW[sum(r["reject"] for r in res if r["hyp"].startswith("H2 (seed"))]
    M["ConfTostEquivCells"] = NUMW[int(sum(tost))]
    (RES / "confirm_bestfixed.json").write_text(json.dumps(bestcmp, indent=1, default=str))
    nh1 = sum(r["reject"] for r in res if r["hyp"] == "H1")
    nh2 = sum(r["reject"] for r in res if r["hyp"] == "H2")
    M["ConfHOneRejected"] = NUMW[nh1]
    M["ConfHTwoRejected"] = NUMW[nh2]
    (RES / "confirm_tests.json").write_text(json.dumps(res, indent=1))
    print("confirm tests:", [(r["hyp"], r["cell"], round(r["p_holm"], 4)) for r in res])
    lines = []
    for p in CONF_POLS:
        cells = []
        for cell in CELLS:
            e = T.get((cell, p))
            if e is None:
                cells.append("-- & --")
                continue
            vt = bold_v(e["viol"][0])
            if e["abst"] >= 0.05 and e["vd"] is not None and np.isfinite(e["vd"]):
                vt += f" [{100 * e['vd']:.1f}]"
            cells.append(f"{100 * e['abs'][0]:.1f} ({e['ratio']:.2f}) & {vt}")
        lines.append(f"{CONF_TEX[p]} & " + " & ".join(cells) + r" \\")
    (PAP / "table_confirm.tex").write_text("\n".join(lines) + "\n")
    print("confirm: ok")


PERT_TEX = {"device_x0.5": r"device $\times0.5$", "device_x1.5": r"device $\times1.5$",
            "hardware_like": "hardware-like", "hardware_frames": "hardware (frames)",
            "pair_corr_0.02": r"correlated, $c=0.02$"}
PERT_W = {"device_x0.5": "DevHalf", "device_x1.5": "DevOneH", "hardware_like": "Hw", "hardware_frames": "HwFr",
          "pair_corr_0.02": "Corr"}
ROB_POLS = ["Oracle (true device)", "ACED", "ACED-deploy", "Depth rule (tomography 2%)"]
ROB_W = {"Oracle (true device)": "OrcTrue", "ACED": "Aced", "ACED-deploy": "Dep", "Depth rule (tomography 2%)": "Dr"}
STACK_POLS = ["Oracle (true device)", "ACED", "ACED-deploy", "ACED-deploy + kept-pair calibration",
              "ACED-deploy + full device calibration", "Depth rule (tomography 2%)"]
STACK_W = {"Oracle (true device)": "OrcTrue", "ACED": "Aced", "ACED-deploy": "Dep",
           "ACED-deploy + kept-pair calibration": "DepKept", "ACED-deploy + full device calibration": "DepCal",
           "Depth rule (tomography 2%)": "Dr"}


def cell_txt(rr):
    gp = np.mean([r["goodput"] for r in rr])
    v = np.mean([r["violation"] for r in rr])
    t = f"{100 * gp:.1f}/{bold_v(v)}"
    ab_ = np.mean([r["abstain"] for r in rr])
    if ab_ >= 0.05:
        vd = pooled_vd(rr)
        if vd is not None and np.isfinite(vd):
            t += f" [{100 * vd:.1f}]"
    return t, gp, v, ab_


def robust_stack():
    rows = load("confirm_robust.json")
    lines = []
    if rows:
        for rg, Ft in (("stress", 0.95), ("realistic", 0.97)):
            for pe in PERT_TEX:
                cells = []
                for p in ROB_POLS:
                    rr = [r for r in rows if r["perturbation"] == pe and r["regime"] == rg and r["policy"] == p]
                    if not rr:
                        cells.append("--")
                        continue
                    t, gp, v, a_ = cell_txt(rr)
                    cells.append(t)
                    w = f"Rob{'Str' if rg == 'stress' else 'Real'}{PERT_W[pe]}{ROB_W[p]}"
                    M[w + "Abs"] = ab(gp)
                    M[w + "Viol"] = pct(v)
                    M[w + "Abst"] = pct(a_)
                    vd = pooled_vd(rr)
                    M[w + "ViolDeliv"] = pct(vd if vd is not None else np.nan)
                lab = ("stress, " if rg == "stress" else "weak, ") + PERT_TEX[pe]
                lines.append(lab + " & " + " & ".join(cells) + r" \\")
        (PAP / "table_confrob.tex").write_text("\n".join(lines) + "\n")
        print("confirm robust: ok")
    rows = load("confirm_stack.json")
    if rows:
        lines = []
        for p in STACK_POLS:
            rr = [r for r in rows if r["policy"] == p]
            if not rr:
                continue
            t, gp, v, a_ = cell_txt(rr)
            w = f"Stack{STACK_W[p]}"
            M[w + "Abs"] = ab(gp)
            M[w + "Viol"] = pct(v)
            M[w + "Abst"] = pct(a_)
            vd = pooled_vd(rr)
            M[w + "ViolDeliv"] = pct(vd if vd is not None else np.nan)
            M[w + "Short"] = f"{1000 * np.nanmean([r.get('shortfall_mean', np.nan) for r in rr]):.1f}"
            name = {"Oracle (true device)": "Oracle (true device)", "ACED": r"\ACED{}",
                    "ACED-deploy": r"\ACED{}-deploy", "ACED-deploy + kept-pair calibration":
                    r"\quad + kept-pair calibration", "ACED-deploy + full device calibration":
                    r"\quad + full device calibration", "Depth rule (tomography 2%)": "Depth rule"}[p]
            lines.append(f"{name} & {100 * gp:.1f} & {bold_v(v)} & {100 * a_:.0f} & "
                         f"{'--' if vd is None or not np.isfinite(vd) else f'{100 * vd:.1f}'}" + r" \\")
        M["StackUnits"] = str(len({(r["scenario"], r["seed"]) for r in rows}))
        M["StackOverhead"] = pct(float(np.mean([r["overhead"] for r in rows])), 0)
        (PAP / "table_stack.tex").write_text("\n".join(lines) + "\n")
        print("stack: ok")


# --------------------------------------------------------------------------- regime map
def rdepth(name):
    return re.search(r"R=(\d)", name).group(1)


MAP_P = (0.0075, 0.02, 0.045, 0.09)
MAP_F = (0.94, 0.95, 0.96, 0.97, 0.98)
FIXED = ("Raw (R=0)", "DEJMPS R=1", "DEJMPS R=2", "DEJMPS R=3")


def regime_map():
    rows = load("regime_map.json")
    if not rows:
        print("map: no data")
        return
    g = defaultdict(list)
    for r in rows:
        g[(r["p"], r["F_target"], r["policy"])].append(r)
    pols = ["ACED", "ACED-deploy", "Tomography 2% + heralds", "Depth rule (tomography 2%)"]
    G = {}
    for p in MAP_P:
        for F in MAP_F:
            orc = g.get((p, F, "Oracle"), [])
            og = sum(r["goodput"] for r in orc)
            if not orc:
                continue
            # best fixed schedule chosen in hindsight: highest goodput among those within the budget, else highest
            fx = []
            for f in FIXED:
                rr = g.get((p, F, f), [])
                if rr:
                    fx.append((np.mean([r["violation"] for r in rr]) <= DELTA, sum(r["goodput"] for r in rr), f))
            safe = [x for x in fx if x[0]]
            best = max(safe or fx, key=lambda x: x[1])
            G[(p, F, "best fixed")] = {"g": best[1] / og if og > 0 else np.nan, "v": np.mean(
                [r["violation"] for r in g[(p, F, best[2])]]), "name": best[2], "safe": best[0]}
            G[(p, F, "Oracle")] = {"g": 1.0 if og > 0 else np.nan, "abs": og / len(orc),
                                   "v": np.mean([r["violation"] for r in orc])}
            for pol in pols:
                rr = g.get((p, F, pol), [])
                if rr:
                    G[(p, F, pol)] = {"g": sum(r["goodput"] for r in rr) / og if og > 0 else np.nan,
                                      "v": np.mean([r["violation"] for r in rr]), "abs": np.mean(
                                          [r["goodput"] for r in rr]), "vd": pooled_vd(rr),
                                      "ab": np.mean([r["abstain"] for r in rr])}
    (RES / "regime_map_summary.json").write_text(json.dumps({f"{k[0]}|{k[1]}|{k[2]}": v for k, v in G.items()},
                                                            indent=1, default=float))
    # figure: advantage over the best fixed schedule, in points of the oracle's goodput
    panels = [("ACED", "(a) ACED"), ("ACED-deploy", "(b) ACED-deploy"),
              ("Tomography 2% + heralds", "(c) tomography (6 pairs) + heralds"),
              ("Depth rule (tomography 2%)", "(d) depth rule")]
    plt.rcParams.update({"font.size": 8, "text.usetex": False})
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.35), sharey=True)
    from matplotlib.patches import Rectangle
    for ax, (pol, title) in zip(axs, panels):
        Z = np.full((len(MAP_P), len(MAP_F)), np.nan)
        for i, p in enumerate(MAP_P):
            for j, F in enumerate(MAP_F):
                a, b = G.get((p, F, pol)), G.get((p, F, "best fixed"))
                if a and b and np.isfinite(a["g"]) and G[(p, F, "Oracle")]["abs"] >= 0.02:
                    Z[i, j] = 100 * (a["g"] - b["g"])
        cm = matplotlib.colormaps["RdBu"].copy()
        cm.set_bad("0.85")
        im = ax.imshow(np.ma.masked_invalid(Z), cmap=cm, vmin=-40, vmax=40, origin="lower", aspect="auto")
        for i, p in enumerate(MAP_P):
            for j, F in enumerate(MAP_F):
                a = G.get((p, F, pol))
                if not G[(p, F, "best fixed")]["safe"]:
                    ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, hatch="///", lw=0, ec="0.45"))
                if a is None or not np.isfinite(Z[i, j]):
                    ax.text(j, i, "low", ha="center", va="center", fontsize=5.5, color="0.35")
                    continue
                txt = f"{Z[i, j]:+.0f}".replace("-", "\u2212") if abs(Z[i, j]) >= 0.5 else "0"
                if a["v"] > DELTA:
                    txt += "\n" + f"v{100 * a['v']:.0f}%"
                ax.text(j, i, txt, ha="center", va="center", fontsize=5.5,
                        color="k" if abs(Z[i, j]) < 25 else "w", fontweight="bold" if a["v"] > DELTA else None)
        ax.set_xticks(range(len(MAP_F)))
        ax.set_xticklabels([f"{F:.2f}"[1:] for F in MAP_F])
        ax.set_yticks(range(len(MAP_P)))
        ax.set_yticklabels([f"{p:g}" for p in MAP_P])
        ax.set_xlabel(r"target $F^\star$")
        ax.set_title(title, fontsize=7)
    axs[0].set_ylabel(r"anisotropy $p$")
    cb = fig.colorbar(im, ax=axs, fraction=0.02, pad=0.015, extend="both")
    cb.set_label("gain over best fixed schedule\n(points of the oracle's goodput)", fontsize=6.5)
    fig.savefig(PAP / "figures" / "fig_map.pdf", bbox_inches="tight")
    plt.close(fig)
    # seed-clustered bootstrap CI of each controller's gain over the best fixed schedule, per cell
    byk = defaultdict(dict)
    for r in rows:
        byk[(r["p"], r["F_target"], r["policy"])][(r["scenario"], r["seed"])] = r["goodput"]
    robust_calls = defaultdict(int)
    rng = np.random.default_rng(31)
    for (p, F) in [(p, F) for p in MAP_P for F in MAP_F]:
        b = G.get((p, F, "best fixed"))
        if not b:
            continue
        o, bf = byk[(p, F, "Oracle")], byk[(p, F, b["name"])]
        seeds = sorted({k[1] for k in o})
        for pol, w in (("ACED", "Aced"), ("ACED-deploy", "Dep"), ("Tomography 2% + heralds", "TomoH"),
                       ("Depth rule (tomography 2%)", "Dr")):
            a = byk[(p, F, pol)]
            gains = []
            for _ in range(2000):
                ss = rng.choice(seeds, len(seeds))
                ks = [k for sd in ss for k in o if k[1] == sd]
                og = sum(o[k] for k in ks)
                if og <= 0:
                    continue
                gains.append(100 * (sum(a[k] for k in ks) - sum(bf[k] for k in ks)) / og)
            if gains and G[(p, F, pol)]["v"] <= DELTA:
                lo, hi = np.percentile(gains, [2.5, 97.5])
                robust_calls[w + "Pos"] += int(lo > 0)
                robust_calls[w + "Neg"] += int(hi < 0)
    for k, v in robust_calls.items():
        M[f"MapCI{k}"] = str(v)
    # macros: count cells where closed loop helps, violations, etc.
    feas = [(p, F) for p in MAP_P for F in MAP_F if (p, F, "Oracle") in G and np.isfinite(G[(p, F, "Oracle")]["g"])]
    M["MapCells"] = str(len(MAP_P) * len(MAP_F))
    M["MapFeasible"] = str(len(feas))
    for pol, w in (("ACED", "Aced"), ("ACED-deploy", "Dep"), ("Depth rule (tomography 2%)", "Dr"),
                   ("Tomography 2% + heralds", "TomoH")):
        d = [100 * (G[(p, F, pol)]["g"] - G[(p, F, "best fixed")]["g"]) for p, F in feas if (p, F, pol) in G]
        v = [G[(p, F, pol)]["v"] for p, F in feas if (p, F, pol) in G]
        if not d:
            continue
        d, v = np.array(d), np.array(v)
        ok = v <= DELTA
        M[f"Map{w}GainFive"] = str(int(np.sum((d >= 5) & ok)))
        M[f"Map{w}LossFive"] = str(int(np.sum((d <= -5) & ok)))
        M[f"Map{w}Tie"] = str(int(np.sum((np.abs(d) < 5) & ok)))
        M[f"Map{w}ViolCells"] = str(int(np.sum(np.array(v) > DELTA)))
        M[f"Map{w}GainMax"] = f"{max(d):.0f}"
        M[f"Map{w}LossMax"] = f"{-min(d):.0f}"
    L = "ABCDE"
    for i, p in enumerate(MAP_P):
        for j, F in enumerate(MAP_F):
            if (p, F, "Oracle") not in G:
                continue
            M[f"MapOrcAbs{L[i]}{L[j]}"] = ab(G[(p, F, "Oracle")]["abs"])
            M[f"MapBest{L[i]}{L[j]}"] = rdepth(G[(p, F, "best fixed")]["name"])
            M[f"MapBestRatio{L[i]}{L[j]}"] = pct(G[(p, F, "best fixed")]["g"], 0)
            for pol, w in (("ACED", "Aced"), ("ACED-deploy", "Dep"), ("Depth rule (tomography 2%)", "Dr")):
                a = G.get((p, F, pol))
                if a:
                    gd = 100 * (a["g"] - G[(p, F, "best fixed")]["g"])
                    M[f"MapGain{w}{L[i]}{L[j]}"] = f"{gd:+.0f}" if abs(gd) >= 0.5 else "0"
                    M[f"MapViol{w}{L[i]}{L[j]}"] = pct(a["v"], 0)
    lines = []
    for p in MAP_P:
        for F in MAP_F:
            if (p, F, "Oracle") not in G:
                continue
            o = G[(p, F, "Oracle")]
            b = G[(p, F, "best fixed")]
            cells = [f"{p:g}", f"{F:.2f}", f"{100 * o['abs']:.1f}",
                     f"{rdepth(b['name'])}{'' if b['safe'] else '*'} ({b['g']:.2f})"]
            for pol in ("ACED", "ACED-deploy", "Tomography 2% + heralds", "Depth rule (tomography 2%)"):
                a = G.get((p, F, pol))
                cells.append("--" if a is None else f"{a['g']:.2f}/{bold_v(a['v'], f'{100 * a[chr(118)]:.0f}')}")
            lines.append(" & ".join(cells) + r" \\")
    (PAP / "table_mapfull.tex").write_text("\n".join(lines) + "\n")
    print("map: ok")


# --------------------------------------------------------------------------- narrowband platform
NB_POLS = ["Oracle", "ACED", "ACED-deploy", "Tomography (3 pairs) + heralds", "Depth rule (tomography 3 pairs)",
           "DEJMPS R=1", "DEJMPS R=2", "DEJMPS R=3"]
NB_TEX = {"Oracle": "Oracle", "ACED": r"\ACED{}", "ACED-deploy": r"\ACED{}-deploy",
          "Tomography (3 pairs) + heralds": r"Tomography (3 pairs) + heralds",
          "Depth rule (tomography 3 pairs)": "Depth rule (3 pairs)", "DEJMPS R=1": "DEJMPS, $R=1$",
          "DEJMPS R=2": "DEJMPS, $R=2$", "DEJMPS R=3": "DEJMPS, $R=3$"}
NB_W = {"Oracle": "Orc", "ACED": "Aced", "ACED-deploy": "Dep", "Tomography (3 pairs) + heralds": "TomoH",
        "Depth rule (tomography 3 pairs)": "Dr", "DEJMPS R=1": "DejOne", "DEJMPS R=2": "DejTwo",
        "DEJMPS R=3": "DejThree"}


def narrowband():
    rows = load("narrowband.json")
    if not rows:
        print("narrowband: no data")
        return
    g = defaultdict(list)
    for r in rows:
        g[(r["comp"], r["F_target"], r["policy"])].append(r)
    cols = [("reference", 0.95), ("reference", 0.97), ("tomo", 0.95), ("tomo", 0.97)]
    lines = []
    for p in NB_POLS:
        cells = []
        for c in cols:
            rr = g.get((c[0], c[1], p), [])
            orc = {(r["scenario"], r["seed"]): r["goodput"] for r in g.get((c[0], c[1], "Oracle"), [])}
            if not rr:
                cells.append("-- & --")
                continue
            gp = np.mean([r["goodput"] for r in rr])
            og = np.mean(list(orc.values()))
            v = np.mean([r["violation"] for r in rr])
            vt = bold_v(v)
            a_ = np.mean([r["abstain"] for r in rr])
            if a_ >= 0.05:
                vd = pooled_vd(rr)
                if vd is not None and np.isfinite(vd):
                    vt += f" [{100 * vd:.1f}]"
            cells.append(f"{100 * gp:.1f} ({gp / og:.2f}) & {vt}")
            w = f"Nb{'Ref' if c[0] == 'reference' else 'Tomo'}{'Five' if c[1] == 0.95 else 'Seven'}{NB_W[p]}"
            M[w + "Abs"] = ab(gp)
            M[w + "Ratio"] = pct(gp / og, 0)
            M[w + "Viol"] = pct(v)
            M[w + "Depth"] = f"{np.mean([r['depth'] for r in rr]):.2f}"
        lines.append(f"{NB_TEX[p]} & " + " & ".join(cells) + r" \\")
    (PAP / "table_nb.tex").write_text("\n".join(lines) + "\n")
    for comp in ("none", "ideal", "reference", "tomo"):
        for F in (0.95, 0.97):
            for p in ("Oracle", "ACED"):
                rr = g.get((comp, F, p), [])
                if rr:
                    w = f"Nb{comp.capitalize()}{'Five' if F == 0.95 else 'Seven'}{NB_W[p]}"
                    M[w + "Abs"] = ab(np.mean([r["goodput"] for r in rr]))
                    M[w + "Viol"] = pct(np.mean([r["violation"] for r in rr]))
            rr = g.get((comp, F, "Oracle"), [])
            if rr:
                M[f"Nb{comp.capitalize()}Fraw"] = f"{np.mean([r['F_raw'] for r in rr]):.3f}"
                M[f"Nb{comp.capitalize()}Overhead"] = pct(np.mean([r["overhead"] for r in rr]))
    # paired ACED vs best fixed and vs depth rule, reference compensation
    for F, fw in ((0.95, "Five"), (0.97, "Seven")):
        a = {(r["scenario"], r["seed"]): r["goodput"] for r in g.get(("reference", F, "ACED"), [])}
        for other, nm in (("DEJMPS R=1", "DejOne"), ("DEJMPS R=2", "DejTwo"), ("DEJMPS R=3", "DejThree"),
                          ("Depth rule (tomography 3 pairs)", "Dr"), ("Tomography (3 pairs) + heralds", "TomoH")):
            o = {(r["scenario"], r["seed"]): r["goodput"] for r in g.get(("reference", F, other), [])}
            ks = [k for k in a if k in o]
            if ks:
                c = boot([a[k] - o[k] for k in ks], seed=21)
                M[f"NbRef{fw}AcedVs{nm}"] = f"{100 * c[0]:+.1f}"
                M[f"NbRef{fw}AcedVs{nm}CI"] = f"{100 * c[1]:+.1f} to {100 * c[2]:+.1f}"
    print("narrowband: ok")


def drall_margin():
    f = RES / "drall_tune.json"
    if f.exists():
        sys.path.insert(0, str(ROOT / "scripts"))
        from run_confirm_extra import chosen_margin
        M["DrAllMargin"] = f"{chosen_margin():.2f}"


def certcomp():
    rows = load("cert_composition.json")
    if not rows:
        return
    fr = []
    for cell in CELLS:
        rr = [r for r in rows if r["regime"] == cell[0] and abs(r["F_target"] - cell[1]) < 1e-9]
        if not rr:
            continue
        w = sum(r["n_withheld"] for r in rr) / max(sum(r["n_withheld"] + r["n_deliv"] for r in rr), 1)
        M[f"Cert{CELL_W[cell]}Withheld"] = pct(w, 0)
        M[f"Cert{CELL_W[cell]}PerRun"] = f"{np.mean([r['n_withheld'] + r['n_deliv'] for r in rr]):.0f}"
        fr.append(w)
    per = [np.mean([r['n_withheld'] + r['n_deliv'] for r in rows if r["regime"] == c[0] and abs(r["F_target"] - c[1]) < 1e-9])
           for c in CELLS]
    M["CertPerRunMin"] = f"{min(per):.0f}"
    M["CertPerRunMax"] = f"{max(per):.0f}"
    if fr:
        M["CertWithheldMin"] = pct(min(fr), 0)
        M["CertWithheldMax"] = pct(max(fr), 0)
    print("certcomp: ok")


def write():
    for k in M:
        assert k.isalpha(), k
    used = set()
    for f in ("main.tex", "supplement.tex"):
        if (PAP / f).exists():
            used |= set(re.findall(r"\\nq([A-Za-z]+)", (PAP / f).read_text()))
    r7 = PAP / "numbers_rev7.tex"            # macros of the measured-drift study (scripts/make_measured.py)
    other = set(re.findall(r"\\newcommand\{\\nq([A-Za-z]+)\}", r7.read_text())) if r7.exists() else set()
    missing = sorted(used - set(M) - other)
    for k in missing:
        M[k] = r"\todo{" + k + "}"
    if missing:
        print("MISSING macros (placeholders):", missing)
    for k in M:
        M[k] = re.sub(r"(?<![\w{^$\\-])-(?=\d)", r"\\ensuremath{-}", M[k])
    txt = "% generated by scripts/make_rev4.py -- do not edit\n" + "".join(
        f"\\newcommand{{\\nq{k}}}{{{v}}}\n" for k, v in sorted(M.items()))
    (PAP / "numbers_rev4.tex").write_text(txt)
    print(f"{len(M)} macros")


if __name__ == "__main__":
    for f in (tuning, confirm, robust_stack, regime_map, narrowband, certcomp, drall_margin):
        f()
    write()
