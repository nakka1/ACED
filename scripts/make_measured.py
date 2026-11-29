"""Measured-drift case: figure, table and macros.

Inputs : data/real/kucera_clean.npz, data/real/kucera_epochs.npz (built by run_measured_drift.py),
         results/measured_drift.json, results/pmd_anchor.json
Outputs: paper/figures/fig_drift.pdf, paper/table_md.tex, paper/numbers_rev7.tex (macros \\nqMd..., \\nqPmd...)
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT))
from make_rev2 import boot, pooled_vd  # noqa: E402
from make_rev4 import NB_POLS, NB_TEX, NB_W, ab, bold_v, pct  # noqa: E402
from real_kucera_load import segments  # noqa: E402

RES, PAP = ROOT / "results", ROOT / "paper"
M: dict[str, str] = {}
DAY = (8, 18)            # local hours counted as daytime
LAGS = np.array([2, 5, 10, 20, 30, 60, 100, 176, 300, 600, 1200, 1800, 3600])


def lag_stats():
    z = np.load(ROOT / "data" / "real" / "kucera_clean.npz")
    t, R = z["t"], z["R"]
    sg = segments(t)
    hour = (t % 86400) / 3600
    day = (hour >= DAY[0]) & (hour < DAY[1])
    out = {"day": [], "night": []}
    for L in LAGS:
        j = np.searchsorted(t, t + L)
        ok = j < len(t)
        j = np.minimum(j, len(t) - 1)
        ok &= (np.abs(t[j] - t - L) < max(3.0, 0.05 * L)) & (sg[j] == sg)
        for nm, msk in (("day", day), ("night", ~day)):
            i = np.where(ok & msk)[0][::3]
            Rr = np.einsum("nji,njk->nik", R[i], R[j[i]])
            inf = 1 - (1 + np.trace(Rr, axis1=1, axis2=2)) / 4
            out[nm].append([np.median(inf), np.percentile(inf, 90), np.percentile(inf, 99), inf.mean()])
    for nm in out:
        out[nm] = np.array(out[nm])
    # macros: all-time percentiles at 60 s and 600 s, and the lag at which the 90th percentile reaches 1e-2
    return out, t, R, sg


def epoch_resid(K):
    z = np.load(ROOT / "data" / "real" / "kucera_epochs.npz")
    t0, Rref, Rbar, seg = z["t0"], z["Rref"], z["Rbar"], z["seg"]
    res = np.empty(len(t0))
    Rc = Rref[0].T
    for i in range(len(t0)):
        if i % K == 0 or seg[i] != seg[i - 1]:
            Rc = Rref[i].T
        res[i] = 1 - (1 + np.trace(Rc @ Rbar[i])) / 4
    return t0, res


def figure(ls):
    plt.rcParams.update({"font.size": 8, "text.usetex": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.5), gridspec_kw={"width_ratios": [1, 1.6]})
    cday, cnight = "#c0392b", "#2c3e7a"
    from matplotlib.lines import Line2D
    for nm, c in (("day", cday), ("night", cnight)):
        s = ls[nm]
        for k, st, lw in ((0, "-", 1.2), (1, "--", 1.0), (2, ":", 1.0)):
            ax1.plot(LAGS, s[:, k], st, color=c, lw=lw)
    h1 = [Line2D([], [], color=cday, lw=1.2), Line2D([], [], color=cnight, lw=1.2)]
    ax1.legend(h1, ["day (08–18 h)", "night"], fontsize=6.3, frameon=False, loc="lower right")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_ylim(1e-6, 1)
    ax1.set_xlabel("time since compensation (s)")
    ax1.set_ylabel("residual infidelity $1-F$")
    ax1.axvline(60, color="0.6", lw=0.6)
    ax1.axvline(600, color="0.6", lw=0.6)
    ax1.text(60, 3e-1, "1 min ", fontsize=6.5, color="0.4", ha="right")
    ax1.text(600, 3e-1, "10 min ", fontsize=6.5, color="0.4", ha="right")
    ax1.set_title("(a) drift of the 14.4-km fibre", fontsize=8, loc="left")
    for K, c, lab in ((10, "#d35400", "reference every 10 min"), (1, "#16a085", "reference every minute")):
        t0, res = epoch_resid(K)
        ax2.plot(t0 / 86400 + 9, np.maximum(res, 1e-6), ".", ms=1.0, color=c, label=lab, rasterized=True)
    ax2.set_yscale("log")
    ax2.set_ylim(1e-7, 1)
    ax2.set_xlabel("date (February 2023)")
    ax2.set_ylabel("epoch residual $1-F$")
    ax2.legend(fontsize=6.5, frameon=False, loc="lower center", ncol=2, markerscale=6)
    ax2.set_title("(b) residual per 60-s epoch after compensation", fontsize=8, loc="left")
    for d in range(9, 17):
        ax2.axvspan(d + DAY[0] / 24, d + DAY[1] / 24, color="0.93", lw=0, zorder=0)
    fig.tight_layout()
    fig.savefig(PAP / "figures" / "fig_drift.pdf")
    fig.savefig(RES / "fig_drift.png", dpi=160)


def macros_drift(ls, t):
    z = np.load(ROOT / "data" / "real" / "kucera_clean.npz")
    M["MdHours"] = f"{(z['t'][-1] - z['t'][0]) / 3600:.0f}"
    M["MdDays"] = f"{(z['t'][-1] - z['t'][0]) / 86400:.0f}"
    for L, w in ((60, "Sixty"), (600, "Sixhundred")):
        k = int(np.where(LAGS == L)[0][0])
        for nm, W in (("day", "Day"), ("night", "Night")):
            m_, e_ = f"{ls[nm][k, 0]:.1e}".split("e")
            M[f"MdLag{w}{W}Med"] = f"\\ensuremath{{{m_}\\times10^{{{int(e_)}}}}}"
            M[f"MdLag{w}{W}Ninety"] = f"{ls[nm][k, 1]:.3f}"
            M[f"MdLag{w}{W}NinetyNine"] = f"{ls[nm][k, 2]:.3f}"
    for K, w in ((1, "One"), (10, "Ten")):
        _, res = epoch_resid(K)
        M[f"MdResK{w}Mean"] = f"{res.mean():.4f}"
        M[f"MdResK{w}NinetyNine"] = f"{np.percentile(res, 99):.3f}"
        M[f"MdResK{w}Max"] = f"{res.max():.2f}"


def pmd_macros():
    f = RES / "pmd_anchor.json"
    if not f.exists():
        return
    d = json.loads(f.read_text())
    M["PmdN"] = str(d["n"])
    M["PmdMean"] = f"{d['mean']:.2f}"
    M["PmdSdRel"] = f"{100 * d['sd_over_mean']:.0f}\\%"
    for p, w in (("0.0075", "Weak"), ("0.09", "Stress"), ("0.02", "Two"), ("0.045", "Four")):
        M[f"PmdBw{w}"] = f"{d['dlam_nm'][p]:.2f}"
        lo, hi = d["p_fixed_lambda"][p]
        M[f"PmdRange{w}"] = f"{lo:.3f} to {hi:.3f}"


COLS = [("reference1", 0.95), ("reference1", 0.97), ("reference10", 0.95), ("reference10", 0.97)]
CW = {"reference1": "KOne", "reference10": "KTen", "tomo": "Tomo", "none": "None", "ideal": "Ideal"}
FW = {0.95: "Five", 0.97: "Seven"}
FIXED = ("DEJMPS R=1", "DEJMPS R=2", "DEJMPS R=3")
FIX_TEX = {"DEJMPS R=1": "one DEJMPS round", "DEJMPS R=2": "two DEJMPS rounds", "DEJMPS R=3": "three DEJMPS rounds"}


def sgn(x):
    return f"{x:+.1f}".replace("-", "\\ensuremath{-}")


def daymask(seed):
    from run_measured_drift import window
    t0 = window(seed)[0]
    h = (t0 % 86400) / 3600
    return (h >= DAY[0]) & (h < DAY[1])


def results():
    f = RES / "measured_drift.json"
    if not f.exists():
        print("measured: no results")
        return
    rows = json.loads(f.read_text())
    g = defaultdict(list)
    for r in rows:
        g[(r["comp"], r["F_target"], r["policy"])].append(r)
    M["MdRuns"] = str(len({r["seed"] for r in rows}))
    lines = []
    for p in NB_POLS:
        cells = []
        for c in COLS:
            rr = g.get((c[0], c[1], p), [])
            og = np.mean([r["goodput"] for r in g.get((c[0], c[1], "Oracle"), [])] or [np.nan])
            if not rr:
                cells.append("-- & --")
                continue
            gp = np.mean([r["goodput"] for r in rr])
            v = np.mean([r["violation"] for r in rr])
            vt = bold_v(v)
            if np.mean([r["abstain"] for r in rr]) >= 0.05:
                vd = pooled_vd(rr)
                if vd is not None and np.isfinite(vd):
                    vt += f" [{100 * vd:.1f}]"
            cells.append(f"{100 * gp:.1f} ({gp / og:.2f}) & {vt}")
        lines.append(f"{NB_TEX[p]} & " + " & ".join(cells) + r" \\")
    (PAP / "table_md.tex").write_text("\n".join(lines) + "\n")
    for (comp, F, p), rr in g.items():
        w = f"Md{CW[comp]}{FW[F]}{NB_W[p]}"
        M[w + "Abs"] = ab(np.mean([r["goodput"] for r in rr]))
        M[w + "Viol"] = pct(np.mean([r["violation"] for r in rr]))
        M[w + "Depth"] = f"{np.mean([r['depth'] for r in rr]):.2f}"
        M[w + "Abst"] = pct(np.mean([r["abstain"] for r in rr]))
        if p == "Oracle":
            M[f"Md{CW[comp]}Fraw"] = f"{np.mean([r['F_raw'] for r in rr]):.3f}"
            M[f"Md{CW[comp]}Resid"] = f"{np.mean([r['resid'] for r in rr]):.4f}"
    # best fixed schedule in hindsight (within budget if possible) and paired differences
    for comp in ("reference1", "reference10", "tomo"):
        for F in (0.95, 0.97):
            fx = {p: g.get((comp, F, p), []) for p in FIXED}
            ok = [p for p in FIXED if fx[p] and np.mean([r["violation"] for r in fx[p]]) <= 0.1]
            pool = ok or [p for p in FIXED if fx[p]]
            if not pool:
                continue
            best = max(pool, key=lambda p: np.mean([r["goodput"] for r in fx[p]]))
            w = f"Md{CW[comp]}{FW[F]}"
            M[w + "BestName"] = FIX_TEX[best]
            M[w + "BestAbs"] = ab(np.mean([r["goodput"] for r in fx[best]]))
            M[w + "BestViol"] = pct(np.mean([r["violation"] for r in fx[best]]))
            M[w + "BestOk"] = "yes" if ok else "no"
            b = {r["seed"]: r["goodput"] for r in fx[best]}
            for p, nm in (("ACED", "Aced"), ("ACED-deploy", "Dep"), ("Tomography (3 pairs) + heralds", "TomoH"),
                          ("Depth rule (tomography 3 pairs)", "Dr")):
                a = {r["seed"]: r["goodput"] for r in g.get((comp, F, p), [])}
                ks = [k for k in a if k in b]
                if ks:
                    c = boot([a[k] - b[k] for k in ks], seed=31)
                    M[f"{w}{nm}VsBest"] = sgn(100 * c[0])
                    M[f"{w}{nm}VsBestCI"] = f"{sgn(100 * c[1])} to {sgn(100 * c[2])}"
                    M[f"{w}{nm}VsBestWins"] = str(sum(a[k] > b[k] for k in ks))
            # day / night split of violation and goodput (reference light every 10 min is the interesting case)
            for p, nm in (("ACED", "Aced"), ("ACED-deploy", "Dep"), (best, "Best"), ("Oracle", "Orc")):
                rr = g.get((comp, F, p), [])
                if not rr:
                    continue
                vd, vn, gd, gn = [], [], [], []
                for r in rr:
                    dm = daymask(r["seed"])
                    v = np.array(r["viol_t"], float)
                    gg = np.array(r["goodput_t"], float)
                    vd += list(v[dm]); vn += list(v[~dm]); gd += list(gg[dm]); gn += list(gg[~dm])
                M[f"{w}{nm}ViolDay"] = pct(np.mean(vd))
                M[f"{w}{nm}ViolNight"] = pct(np.mean(vn))
                M[f"{w}{nm}AbsDay"] = ab(np.mean(gd))
                M[f"{w}{nm}AbsNight"] = ab(np.mean(gn))
    # worst single run of ACED-deploy and ACED
    for comp in ("reference1", "reference10", "tomo"):
        for F in (0.95, 0.97):
            for p, nm in (("ACED", "Aced"), ("ACED-deploy", "Dep")):
                rr = g.get((comp, F, p), [])
                if rr:
                    M[f"Md{CW[comp]}{FW[F]}{nm}ViolMax"] = pct(max(r["violation"] for r in rr))
                    M[f"Md{CW[comp]}{FW[F]}{nm}RunsOver"] = str(sum(r["violation"] > 0.1 for r in rr))
    print("measured: ok")


def write_macros():
    lines = ["% generated by scripts/make_measured.py"]
    for k, v in sorted(M.items()):
        lines.append(f"\\newcommand{{\\nq{k}}}{{{v}}}")
    (PAP / "numbers_rev7.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    ls, t, R, sg = lag_stats()
    figure(ls)
    macros_drift(ls, t)
    results()
    write_macros()
