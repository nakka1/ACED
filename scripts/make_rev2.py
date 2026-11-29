"""Numbers and tables for the second revision (compensation, identifiability, baselines, targets,
held-out seeds, robustness remedies, hardware split-sample tests, SeQUeNCe v2).

Writes paper/numbers_rev2.tex (macros \\nr...) and paper/table_{comp,target,robust2,seq2}.tex.
Usage: python scripts/make_rev2.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))

RES = ROOT / "results"
PAP = ROOT / "paper"
DRIFT = ("slow_drift", "fast_drift", "jumps", "diurnal")
M = {}          # macro name -> text


def load(name):
    f = RES / name
    return json.loads(f.read_text()) if f.exists() else None


def boot(x, seed=0, n=4000):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    b = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return (float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)))


def pct(x, nd=0):
    return "--" if x is None or not np.isfinite(x) else f"{100 * x:.{nd}f}\\%"


def pci(c, nd=0):
    return f"{100 * c[1]:.{nd}f}--{100 * c[2]:.{nd}f}\\%"


def pval(p):
    if p is None or not np.isfinite(p):
        return "--"
    if p < 1e-3:
        e = int(np.floor(np.log10(p)))
        m = p / 10 ** e
        return f"\\ensuremath{{{m:.0f}\\times10^{{{e}}}}}" if round(m) != 1 else f"\\ensuremath{{10^{{{e}}}}}"
    return f"{p:.3f}"


def wilcox(d):
    d = np.asarray(d, float)
    return float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0


def pooled_vd(rr):
    """Violation rate among delivering epochs, pooled over runs (violations / deliveries). Averaging per-run rates
    would count runs that never deliver as zero; pooling does not."""
    if rr and all("n_deliv" in r for r in rr):
        d = sum(r["n_deliv"] for r in rr)
        return float(sum(r["n_viol"] for r in rr) / d) if d else float("nan")
    if rr and all("deliv_frac" in r for r in rr):
        d = sum(r["deliv_frac"] for r in rr)
        return float(sum(r["violation"] for r in rr) / d) if d else float("nan")
    return float(np.nanmean([r["viol_deliv"] for r in rr])) if rr and all("viol_deliv" in r for r in rr) else None


def num(x, nd=2):
    return "--" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


# --------------------------------------------------------------------------- compensation
COMP_TEX = {"none": "none", "oracle": "ideal", "tomo 5%": r"tomography 5\%", "tomo 10%": r"tomography 10\%"}
DIST_TEX = {"Raw (R=0)": "raw ($R=0$)", "DEJMPS R=2": "DEJMPS, $R=2$", "ACED": r"\ACED{}", "Oracle": "oracle"}


def comp():
    rows = load("compensation.json")
    if not rows:
        print("comp: no data")
        return
    g = defaultdict(dict)
    for r in rows:
        g[(r["kappa"], r["comp"], r["policy"])][(r["scenario"], r["seed"])] = r
    lines = []
    for c in ("none", "oracle", "tomo 5%", "tomo 10%"):
        for p in ("Raw (R=0)", "DEJMPS R=2", "ACED", "Oracle"):
            cells = []
            for k in (1.0, 0.5, 0.0):
                rr = list(g[(k, c, p)].values())
                if not rr:
                    cells.append("-- & --")
                    continue
                gp = np.mean([r["goodput"] for r in rr])
                vi = np.mean([r["violation"] for r in rr])
                vt = f"{100 * vi:.1f}"
                if vi > 0.1:
                    vt = r"\textbf{" + vt + "}"
                cells.append(f"{100 * gp:.1f} & {vt}")
            lines.append(f"{COMP_TEX[c]} & {DIST_TEX[p]} & " + " & ".join(cells) + r" \\")
        lines.append(r"\addlinespace[2pt]")
    (PAP / "table_comp.tex").write_text("\n".join(lines[:-1]) + "\n")
    W = {1.0: "KOne", 0.5: "KHalf", 0.0: "KZero"}
    CW = {"none": "None", "oracle": "Ideal", "tomo 5%": "TomoFive", "tomo 10%": "TomoTen"}
    PW = {"Raw (R=0)": "Raw", "DEJMPS R=2": "DejTwo", "ACED": "Aced", "Oracle": "Orc"}
    for k in (1.0, 0.5, 0.0):
        for c in CW:
            for p in PW:
                rr = list(g[(k, c, p)].values())
                if rr:
                    M[f"Comp{W[k]}{CW[c]}{PW[p]}G"] = f"{100 * np.mean([r['goodput'] for r in rr]):.1f}"
                    M[f"Comp{W[k]}{CW[c]}{PW[p]}V"] = pct(np.mean([r["violation"] for r in rr]), 1)
        # raw fidelity after compensation
        for c in CW:
            rr = list(g[(k, c, "Oracle")].values())
            if rr:
                M[f"Comp{W[k]}{CW[c]}Fraw"] = f"{np.mean([r['F_raw'] for r in rr]):.3f}"
        # paired: compensation (tomo 10%) + ACED vs ACED alone, absolute goodput difference
        for c in ("tomo 10%", "oracle"):
            a, b = g[(k, c, "ACED")], g[(k, "none", "ACED")]
            keys = sorted(set(a) & set(b))
            if keys:
                d = [a[x]["goodput"] - b[x]["goodput"] for x in keys]
                ci = boot(d, seed=11)
                M[f"Comp{W[k]}{CW[c]}GainAced"] = f"{100 * ci[0]:+.1f}"
                M[f"Comp{W[k]}{CW[c]}GainAcedCI"] = f"{100 * ci[1]:+.1f} to {100 * ci[2]:+.1f}"
                M[f"Comp{W[k]}{CW[c]}GainAcedP"] = pval(wilcox(d))
                M[f"Comp{W[k]}{CW[c]}GainAcedWins"] = str(int(np.sum(np.array(d) > 0)))
                M["CompUnits"] = str(len(keys))
    from run_compensation import channel_sequence
    from aced.compensation import compensation_gain
    gp, gr = [], []
    for sc in DRIFT:
        for seed in range(12):
            gp += [compensation_gain(Mx) for Mx in channel_sequence(sc, seed, 0.0)]
            gr += [compensation_gain(Mx) for Mx in channel_sequence(sc, seed, 1.0)]
    e = int(np.floor(np.log10(max(gp))))
    M["CompGainMaxPmd"] = f"\\ensuremath{{{max(gp) / 10 ** e:.1f}\\times10^{{{e}}}}}"
    M["CompGainMeanRot"] = f"{np.mean(gr):.3f}"
    tune = load("compensation_tune.json")
    if tune:
        fg = sorted({r["forget"] for r in tune})
        M["CompForgetGrid"] = ", ".join(f"{x:g}" for x in fg)
    print("comp: ok")


# --------------------------------------------------------------------------- Fisher / drift / hardware
def fisher():
    F = load("fisher_joint.json")
    if not F:
        return
    for d, name in (("three sequences cycled, R=3", "ThreeSeq"), ("tomography 10% + one sequence, R=3", "Tomo")):
        e2 = [F[s][d]["epochs_10pct_p2"] for s in F]
        em = [F[s][d]["epochs_10pct_pm"] for s in F]
        M[f"Fisher{name}EpochsMin"] = f"{min(e2 + em):,.0f}".replace(",", "\\,")
        M[f"Fisher{name}EpochsMax"] = f"{max(e2 + em):,.0f}".replace(",", "\\,")
        M[f"Fisher{name}EpochsPtwo"] = f"{min(e2):,.0f}--{max(e2):,.0f}".replace(",", "\\,")
        M[f"Fisher{name}EpochsPm"] = f"{min(em):,.0f}--{max(em):,.0f}".replace(",", "\\,")
    print("fisher: ok")


def drift():
    D = load("drift_mapping.json")
    if not D:
        return
    W = {"slow_drift": "Slow", "fast_drift": "Fast", "jumps": "Jumps", "diurnal": "Diurnal",
         "fast_drift_x2": "FastTwo", "frequent_jumps": "FreqJumps", "heavy_tail": "Heavy"}
    for k, w in W.items():
        M[f"Drift{w}Rms"] = f"{D[k]['rms']:.2f}"
        M[f"Drift{w}Pnn"] = f"{D[k]['p99']:.2f}"
        M[f"Drift{w}Max"] = f"{D[k]['max']:.1f}"
        M[f"Drift{w}Above"] = pct(D[k]["frac_above_eta_max"], 1)
        if "decorrelation_epochs" in D[k]:
            M[f"Drift{w}Decorr"] = f"{D[k]['decorrelation_epochs']:.0f}"
    print("drift: ok")


def hardware():
    A = load("ibm_hw_ibm_fez_20260923T024728Z_analysis.json")
    if not A or "split_sample" not in A:
        return
    s = A["split_sample"]
    M["HwSplitZ"] = f"{s['z_test_rms_median']:.2f}"
    M["HwSplitZlo"], M["HwSplitZhi"] = (f"{x:.2f}" for x in s["z_test_rms_q"])
    M["HwSplitColl"] = f"{s['z_collapse_rms_median']:.2f}"
    M["HwSplitColllo"], M["HwSplitCollhi"] = (f"{x:.2f}" for x in s["z_collapse_rms_q"])
    M["HwSplitN"] = str(s["n_splits"])
    fs = A["fidelity_summary"]
    M["HwPartnerPredMax"] = f"{100 * fs['partner_pred_absmax']:.2f}"
    M["HwPartnerPredMean"] = f"{100 * max(abs(v) for v in fs['partner_pred'].values()):.2f}"
    z = [fs["partner_mean"][k] / fs["partner_se"][k] for k in fs["partner_mean"]]
    chi = float(np.sum(np.square(z)))
    M["HwPartnerChi"] = f"{chi:.1f}"
    M["HwPartnerChiP"] = f"{stats.chi2.sf(chi, len(z)):.2f}"
    print("hardware: ok")


# --------------------------------------------------------------------------- risk-neutral diagnosis
def riskneutral():
    rows = load("paper_main.json")
    if not rows:
        return
    for pol, w in (("ACED: risk-neutral", "Rn"), ("ACED", "Aced")):
        rs = [r for r in rows if r["policy"] == pol and r["scenario"] in DRIFT and "p_ok" in r]
        p = np.concatenate([r["p_ok"] for r in rs])
        o = np.concatenate([r["ok"] for r in rs])
        for lo, hi, nm in ((0.0, 0.5, "Low"), (0.5, 0.9, "Mid")):
            m = (p >= lo) & (p < hi)
            if m.sum():
                M[f"Calib{w}{nm}Pred"] = pct(p[m].mean())
                M[f"Calib{w}{nm}Obs"] = pct(o[m].mean())
                M[f"Calib{w}{nm}Frac"] = pct(m.mean())
        M[f"Calib{w}Depth"] = f"{np.mean([r['depth'] for r in rs]):.2f}"
    for pol, w in (("ACED: risk-neutral, M=512", "RnBig"), ("ACED: risk-neutral, R>=1", "RnDeep"), ("ACED", "Aced")):
        rs = [r for r in rows if r["policy"] == pol and r["scenario"] in DRIFT and "u_usage" in r]
        if rs:
            M[f"RawFrac{w}"] = pct(np.mean([1 - sum(r["u_usage"].values()) for r in rs]))
            M[f"EstErr{w}"] = f"{np.mean([r['est_err'] for r in rs]):.3f}"
            M[f"Depth{w}"] = f"{np.mean([r['depth'] for r in rs]):.2f}"
        M[f"Calib{w}EstErr"] = f"{np.mean([r['est_err'] for r in rs]):.3f}"
    print("riskneutral: ok")


# --------------------------------------------------------------------------- held-out seeds and targets
def ratio_table(rows, pols, ref="Oracle"):
    base = {(r["scenario"], r["seed"]): r["goodput"] for r in rows if r["policy"] == ref and r["scenario"] in DRIFT}
    out = {}
    for p in pols:
        rr = [r for r in rows if r["policy"] == p and r["scenario"] in DRIFT and base.get((r["scenario"], r["seed"]), 0) > 0]
        if not rr:
            continue
        out[p] = {"ratio": boot([r["goodput"] / base[(r["scenario"], r["seed"])] for r in rr], seed=1),
                  "viol": boot([r["violation"] for r in rr], seed=2),
                  "abs": float(np.mean([r["goodput"] for r in rr])), "n": len(rr),
                  "violmax": float(max(r["violation"] for r in rr)),
                  "shortfall": [x for r in rr for x in r.get("shortfall", [])]}
    return out


HOLD_W = {"ACED": "Aced", "ACED (device-aware)": "Acedj", "Tomography 10%": "Tomo", "Tomography 10% + heralds": "TomoH",
          "Distimation in-band (W=21)": "Inband", "DEJMPS R=3": "DejThree", "DEJMPS R=2": "DejTwo",
          "ACED robust (abstention + LCB z=1)": "Rob", "Disti-Mator plug-in (10%, W=20)": "Disti",
          "ACED: risk-neutral": "Rn", "ACED + LCB (z=1)": "Lcb", "Oracle": "Orc"}


def holdout():
    rows = load("paper_main_holdout.json")
    if not rows:
        print("holdout: no data")
        return
    T = ratio_table(rows, list(HOLD_W))
    for p, e in T.items():
        w = HOLD_W[p]
        M[f"Hold{w}Ratio"] = pct(e["ratio"][0])
        M[f"Hold{w}RatioCI"] = pci(e["ratio"])
        M[f"Hold{w}Viol"] = pct(e["viol"][0], 1)
        M[f"Hold{w}ViolCI"] = pci(e["viol"], 1)
        M[f"Hold{w}Abs"] = f"{100 * e['abs']:.1f}"
        sf = np.array(e["shortfall"])
        if len(sf):
            M[f"Sev{w}Med"] = f"{1e3 * np.median(sf):.1f}"
            M[f"Sev{w}Pnine"] = f"{1e3 * np.quantile(sf, 0.9):.1f}"
            M[f"Sev{w}Small"] = pct(np.mean(sf < 0.005))
            M[f"Sev{w}Max"] = f"{1e3 * sf.max():.0f}"
    M["HoldUnits"] = str(T.get("ACED", {}).get("n", ""))
    (RES / "rev2_holdout_stats.json").write_text(json.dumps({p: {k: v for k, v in e.items() if k != "shortfall"}
                                                             for p, e in T.items()}, indent=1))
    print("holdout:", {p: (round(e["ratio"][0], 3), round(e["viol"][0], 3)) for p, e in T.items()})


TGT_POLS = ["Oracle", "Oracle (R<=4)", "ACED", "ACED (R<=4)", "ACED robust (abstention + LCB z=1)",
            "Tomography 10% + heralds", "Distimation in-band (W=21)", "DEJMPS R=3"]
TGT_TEX = {"Oracle": "Oracle", "Oracle (R<=4)": r"Oracle, $R\le4$", "ACED": r"\ACED{}", "ACED (R<=4)": r"\ACED{}, $R\le4$",
           "ACED robust (abstention + LCB z=1)": r"\ACED{} robust", "Tomography 10% + heralds": r"Tomography 10\% + heralds",
           "Distimation in-band (W=21)": r"In-band distimation, $W{=}21$", "DEJMPS R=3": "DEJMPS, $R=3$"}
TGT_W = {"Oracle": "Orc", "Oracle (R<=4)": "OrcFour", "ACED": "Aced", "ACED (R<=4)": "AcedFour",
         "ACED robust (abstention + LCB z=1)": "Rob", "Tomography 10% + heralds": "TomoH",
         "Distimation in-band (W=21)": "Inband", "DEJMPS R=3": "DejThree"}


def targets():
    data = {0.93: load("paper_main_target0.93.json"), 0.95: load("paper_main.json"), 0.97: load("paper_main_target0.97.json")}
    if not data[0.93] and not data[0.97]:
        print("targets: no data")
        return
    TT = {t: ratio_table(rows, TGT_POLS) if rows else {} for t, rows in data.items()}
    lines = []
    for p in TGT_POLS:
        cells = []
        for t in (0.93, 0.95, 0.97):
            e = TT[t].get(p)
            if not e:
                cells.append("-- & --")
                continue
            vt = f"{100 * e['viol'][0]:.1f}"
            if e["viol"][0] > 0.1:
                vt = r"\textbf{" + vt + "}"
            cells.append(f"{100 * e['abs']:.1f} ({e['ratio'][0]:.2f}) & {vt}")
        lines.append(f"{TGT_TEX[p]} & " + " & ".join(cells) + r" \\")
    (PAP / "table_target.tex").write_text("\n".join(lines) + "\n")
    TW = {0.93: "NinetyThree", 0.95: "NinetyFive", 0.97: "NinetySeven"}
    for t, T in TT.items():
        for p, e in T.items():
            M[f"Tgt{TW[t]}{TGT_W[p]}Ratio"] = pct(e["ratio"][0])
            M[f"Tgt{TW[t]}{TGT_W[p]}Viol"] = pct(e["viol"][0], 1)
            M[f"Tgt{TW[t]}{TGT_W[p]}Abs"] = f"{100 * e['abs']:.1f}"
    print("targets: ok")


# --------------------------------------------------------------------------- robustness remedies
R2_POLS = ["Oracle (true model)", "Oracle", "ACED", "ACED (device-aware)", "ACED dev.-aware, floor",
           "ACED robust dev.-aware, floor", "ACED dev.-aware + periodic tomography", "Tomography 10% + heralds, dev.-aware",
           "ACED dev.-aware + kept-pair cal.", "ACED dev.-aware, frame-wise", "ACED dev.-aware, frame-wise + kept-pair cal.",
           "ACED dev.-aware, frame-wise + kept-pair cal. (-20%)", "ACED robust dev.-aware, frame-wise + kept-pair cal.",
           "ACED robust, device-aware"]
R2_W = {"Oracle (true model)": "OrcTrue", "Oracle": "OrcNom", "ACED": "Aced", "ACED (device-aware)": "Acedj",
        "ACED dev.-aware, floor": "Floor", "ACED robust dev.-aware, floor": "RobFloor",
        "ACED dev.-aware + periodic tomography": "PerTomo", "Tomography 10% + heralds, dev.-aware": "TomoHj",
        "ACED dev.-aware + kept-pair cal.": "KeptCal", "ACED dev.-aware, frame-wise": "Framew",
        "ACED dev.-aware, frame-wise + kept-pair cal.": "FramewCal",
        "ACED dev.-aware, frame-wise + kept-pair cal. (-20%)": "FramewCalBias",
        "ACED robust dev.-aware, frame-wise + kept-pair cal.": "RobFramewCal", "ACED robust, device-aware": "Robj",
        "ACED + certification 5%": "Cert", "ACED dev.-aware + certification 5%": "CertJ",
        "ACED robust dev.-aware + certification 5%": "RobCert", "ACED, calibrated device": "Cal",
        "ACED, calibrated device (-20%)": "CalBias"}
PERT_W = {"device_x0.5": "DevHalf", "device_x1.25": "DevOneQ", "device_x1.5": "DevOneH", "device_x2": "DevTwo",
          "hardware_like": "Hw", "hardware_frames": "HwFr"}
R2_TEX = {"ACED dev.-aware, floor": r"dev.-aware, prior $\ge1$", "ACED robust dev.-aware, floor": r"robust dev.-aware, prior $\ge1$",
          "ACED dev.-aware + periodic tomography": "dev.-aware + periodic tomography",
          "Tomography 10% + heralds, dev.-aware": r"Tomography 10\% + heralds, dev.-aware",
          "ACED dev.-aware + kept-pair cal.": "dev.-aware + kept-pair calibration",
          "ACED dev.-aware, frame-wise": "dev.-aware, frame-wise",
          "ACED dev.-aware, frame-wise + kept-pair cal.": "frame-wise + kept-pair calibration",
          "ACED dev.-aware, frame-wise + kept-pair cal. (-20%)": r"frame-wise + kept-pair cal.\ ($-20\%$)",
          "ACED robust dev.-aware, frame-wise + kept-pair cal.": "robust, frame-wise + kept-pair cal.",
          "ACED (device-aware)": "dev.-aware", "ACED": r"\ACED{}", "Oracle": "Oracle, nominal model",
          "ACED robust, device-aware": "robust, dev.-aware", "ACED + certification 5%": r"\ACED{} + certification 5\%",
          "ACED dev.-aware + certification 5%": r"dev.-aware + certification 5\%",
          "ACED robust dev.-aware + certification 5%": r"robust dev.-aware + certification 5\%",
          "ACED, calibrated device": r"\ACED{}, device calibrated locally",
          "ACED, calibrated device (-20%)": r"\ACED{}, device calibrated, $-20\%$"}


def robust2():
    rows = load("robustness.json")
    if not rows:
        return
    ref = {(r["perturbation"], r["family"], r["seed"]): r["goodput"] for r in rows if r["policy"] == "Oracle (true model)"}
    out = {}
    for pert, pw in PERT_W.items():
        for p, w in R2_W.items():
            rr = [r for r in rows if r["perturbation"] == pert and r["policy"] == p]
            if not rr:
                continue
            rat = [r["goodput"] / ref[(pert, r["family"], r["seed"])] for r in rr if ref.get((pert, r["family"], r["seed"]), 0) > 0]
            v = boot([r["violation"] for r in rr], seed=7)
            e = {"ratio": boot(rat, seed=6), "viol": v, "abs": float(np.mean([r["goodput"] for r in rr])),
                 "abstain": float(np.mean([r["abstain"] for r in rr])), "n": len(rr),
                 "viol_deliv": pooled_vd(rr)}
            if e["viol_deliv"] is not None:
                M[f"Rt{pw}{w}ViolDeliv"] = pct(e["viol_deliv"])
            out[f"{pert}|{p}"] = e
            M[f"Rt{pw}{w}Viol"] = pct(v[0], 1)
            M[f"Rt{pw}{w}ViolCI"] = pci(v, 1)
            M[f"Rt{pw}{w}Ratio"] = f"{e['ratio'][0]:.2f}"
            M[f"Rt{pw}{w}Abs"] = f"{100 * e['abs']:.1f}"
            M[f"Rt{pw}{w}Abst"] = pct(e["abstain"])
            M[f"Rt{pw}{w}ViolMax"] = pct(max(r["violation"] for r in rr))
    # remedies table: rows = controllers, columns = device x1.25, x1.5, x2, hardware-like, hardware (frames)
    cols = ["device_x0.5", "device_x1.25", "device_x1.5", "device_x2", "hardware_like", "hardware_frames"]
    rows_ = ["ACED", "ACED (device-aware)", "ACED dev.-aware, floor", "ACED robust dev.-aware, floor",
             "ACED dev.-aware + periodic tomography", "Tomography 10% + heralds, dev.-aware",
             "ACED dev.-aware + kept-pair cal.", "ACED dev.-aware, frame-wise", "ACED dev.-aware, frame-wise + kept-pair cal.",
             "ACED dev.-aware, frame-wise + kept-pair cal. (-20%)", "ACED robust dev.-aware, frame-wise + kept-pair cal.",
             "ACED + certification 5%", "ACED dev.-aware + certification 5%", "ACED robust dev.-aware + certification 5%",
             "ACED, calibrated device", "ACED, calibrated device (-20%)"]
    lines = []
    for p in rows_:
        cells = []
        for c in cols:
            e = out.get(f"{c}|{p}")
            if not e:
                cells.append("--")
                continue
            vt = f"{100 * e['viol'][0]:.1f}"
            if e["viol"][0] > 0.1:
                vt = r"\textbf{" + vt + "}"
            if e["abstain"] >= 0.05 and e.get("viol_deliv") is not None:
                vt += f" [{100 * e['viol_deliv']:.0f}]"
            cells.append(f"{100 * e['abs']:.1f} / {vt}")
        lines.append(f"{R2_TEX[p]} & " + " & ".join(cells) + r" \\")
    # absolute goodput of the true-model oracle as reference row
    ref_cells = []
    for c in cols:
        e = out.get(f"{c}|Oracle (true model)")
        ref_cells.append(f"{100 * e['abs']:.1f} / {100 * e['viol'][0]:.1f}" if e else "--")
    lines.insert(0, "Oracle, true model & " + " & ".join(ref_cells) + r" \\ \addlinespace[2pt]")
    (PAP / "table_robust2.tex").write_text("\n".join(lines) + "\n")
    (RES / "rev2_robust_stats.json").write_text(json.dumps(out, indent=1))
    print("robust2: ok")


# --------------------------------------------------------------------------- budget exponent of the cycled variant
def budget_alpha():
    rows = load("paper_budget.json")
    if not rows:
        return
    Ns = sorted({r["N"] for r in rows})
    # slope of the tracking bound itself over the tested range of N (sigma^2 << V fails at large N)
    from aced.bell import LocalNoise
    from aced.link import SCENARIOS
    from aced.theory import fisher_information, tracking_rmse
    nisq = LocalNoise(p1=1e-3, p2=1e-2, pm=1e-2)
    I = float(fisher_information(np.array([0.9]), nisq)[0])
    bs = []
    for sc in sorted({r["scenario"] for r in rows}):
        sig = []
        for seed in range(4):
            q = SCENARIOS[sc].generate(seed)
            for u in (1, 2, 3):
                x = q[:, 0] + q[:, u]
                sig.append(np.sqrt(np.mean(np.diff(x) ** 2)))
        b = [tracking_rmse(float(np.mean(sig)), N / 2, I) for N in Ns]
        bs.append(-np.polyfit(np.log(Ns), np.log(b), 1)[0])
    M["AlphaBoundMin"], M["AlphaBoundMax"] = f"{min(bs):.2f}", f"{max(bs):.2f}"
    for p, w in (("ACED", "Aced"), ("ACED, first frame cycled", "Cyc"), ("ACED + frame coverage (1/5)", "CovFive")):
        sl = []
        for sc in sorted({r["scenario"] for r in rows}):
            e = [np.nanmean([r["est_err"] for r in rows if r["policy"] == p and r["scenario"] == sc and r["N"] == N
                             and r.get("est_err") is not None] or [np.nan]) for N in Ns]
            if np.all(np.isfinite(e)):
                sl.append(-np.polyfit(np.log(Ns), np.log(e), 1)[0])
        if sl:
            M[f"Alpha{w}Min"] = f"{min(sl):.2f}"
            M[f"Alpha{w}Max"] = f"{max(sl):.2f}"
    print("budget_alpha: ok")


def frontier():
    rows = load("frontier.json")
    if not rows:
        print("frontier: no data")
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    base = {(r["scenario"], r["seed"]): r["goodput"] for r in rows if r["config"] == "Oracle"}
    cfgs = sorted({r["config"] for r in rows if r["config"] != "Oracle"})
    E = {}
    for c in cfgs:
        rr = [r for r in rows if r["config"] == c and base.get((r["scenario"], r["seed"]), 0) > 0]
        E[c] = {"ratio": boot([r["goodput"] / base[(r["scenario"], r["seed"])] for r in rr], seed=1),
                "abs": float(np.mean([r["goodput"] for r in rr])),
                "viol": boot([r["violation"] for r in rr], seed=2),
                "viol_pair": float(np.mean([r["viol_pair"] for r in rr])),
                "viol_deliv": pooled_vd(rr),
                "overhead": float(np.mean([r["overhead"] for r in rr])), "n": len(rr)}
    (RES / "rev3_frontier_stats.json").write_text(json.dumps(E, indent=1))
    DW = {0.02: "Two", 0.05: "Five", 0.1: "Ten", 0.2: "Twenty"}
    for d, w in DW.items():
        for key, nm in ((f"ACED, delta={d}", "Aced"), (f"Tomo+heralds 27 pairs, delta={d}", "TomoBig"),
                        (f"Tomo+heralds 6 pairs, delta={d}", "TomoSmall")):
            e = E.get(key)
            if e:
                M[f"Fr{nm}{w}Ratio"] = pct(e["ratio"][0])
                M[f"Fr{nm}{w}Viol"] = pct(e["viol"][0], 1)
                M[f"Fr{nm}{w}ViolPair"] = pct(e["viol_pair"], 1)
    for n, w in ((3, "Three"), (6, "Six"), (12, "Twelve"), (27, "TwentySeven")):
        e = E.get(f"Tomo+heralds {n} pairs, delta=0.1")
        if e:
            M[f"FrSac{w}Ratio"] = pct(e["ratio"][0])
            M[f"FrSac{w}Viol"] = pct(e["viol"][0], 1)
            M[f"FrSac{w}Pct"] = f"{100 * e['overhead']:.1f}"
    # paired difference ACED vs best hybrid at the same delta
    for d, w in DW.items():
        a = {(r["scenario"], r["seed"]): r["goodput"] for r in rows if r["config"] == f"ACED, delta={d}"}
        for n, nm in ((6, "Small"), (27, "Big")):
            h = {(r["scenario"], r["seed"]): r["goodput"] for r in rows if r["config"] == f"Tomo+heralds {n} pairs, delta={d}"}
            ks = [k for k in a if k in h and base.get(k, 0) > 0]
            if ks:
                dd = [(a[k] - h[k]) / base[k] for k in ks]
                ci = boot(dd, seed=21)
                M[f"FrDiff{nm}{w}"] = f"{100 * ci[0]:+.1f}"
                M[f"FrDiff{nm}{w}CI"] = f"{100 * ci[1]:+.1f} to {100 * ci[2]:+.1f}"
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    ser = [("ACED", "ACED, delta={}", "#c0392b", "o", "-"),
           ("Tomography (27 pairs) + heralds", "Tomo+heralds 27 pairs, delta={}", "#2471a3", "s", "--"),
           ("Tomography (6 pairs) + heralds", "Tomo+heralds 6 pairs, delta={}", "#17a589", "^", ":")]
    for lab, key, col, mk, ls in ser:
        xs = [100 * E[key.format(d)]["viol"][0] for d in DW if key.format(d) in E]
        ys = [E[key.format(d)]["ratio"][0] for d in DW if key.format(d) in E]
        ax.plot(xs, ys, ls, color=col, lw=1.2, marker=mk, ms=4.5, label=lab, mec="white", mew=0.6)
        es = [E[key.format(d)] for d in DW if key.format(d) in E]
        ax.errorbar(xs, ys, yerr=[[e["ratio"][0] - e["ratio"][1] for e in es], [e["ratio"][2] - e["ratio"][0] for e in es]],
                    xerr=[[100 * (e["viol"][0] - e["viol"][1]) for e in es], [100 * (e["viol"][2] - e["viol"][0]) for e in es]],
                    fmt="none", ecolor=col, elinewidth=0.6, alpha=0.6, capsize=0)
        if lab == "ACED":
            for d, x, y in zip(DW, xs, ys):
                ax.annotate(rf"$\delta={d:g}$", (x, y), textcoords="offset points", xytext=(4, -9), fontsize=6,
                            color="#333333")
    for n, mk in ((3, "v"), (12, "D")):
        e = E.get(f"Tomo+heralds {n} pairs, delta=0.1")
        if e:
            ax.plot(100 * e["viol"][0], e["ratio"][0], mk, color="#555555", ms=4, mfc="none",
                    label=f"Tomography ({n} pairs) + heralds, $\\delta=0.1$")
    ax.set_xlabel("realized violation rate (%)", fontsize=7)
    ax.set_ylabel("goodput / oracle", fontsize=7)
    ax.tick_params(labelsize=6.5)
    ax.grid(alpha=0.25, lw=0.4)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(fontsize=5.5, frameon=False, loc="lower right")
    fig.savefig(PAP / "figures" / "fig_frontier.pdf", bbox_inches="tight")
    fig.savefig(RES / "fig_frontier.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("frontier: ok")


REAL_ORDER = ["Oracle", "Oracle (DEJMPS frames)", "ACED", "ACED (device-aware)", "ACED robust (abstention + LCB z=1)",
              "ACED: DEJMPS frames only", "Tomography 10% + heralds", "Tomo+heralds 6 pairs", "Tomography 10%",
              "Distimation in-band (W=21)", "DEJMPS R=2", "DEJMPS R=3"]
REAL_TEX = {"Oracle": "Oracle", "Oracle (DEJMPS frames)": "Oracle, DEJMPS frames only", "ACED": r"\ACED{}",
            "ACED (device-aware)": r"\ACED{}, device-aware", "ACED robust (abstention + LCB z=1)": r"\ACED{} robust",
            "ACED: DEJMPS frames only": r"\ACED{}, DEJMPS frames only",
            "Tomography 10% + heralds": r"Tomography 10\% + heralds", "Tomo+heralds 6 pairs": r"Tomography 2\% + heralds",
            "Tomography 10%": r"Tomography 10\%", "Distimation in-band (W=21)": r"In-band distimation, $W{=}21$",
            "DEJMPS R=2": "DEJMPS, $R=2$", "DEJMPS R=3": "DEJMPS, $R=3$"}
REAL_W = {"Oracle": "Orc", "Oracle (DEJMPS frames)": "OrcDej", "ACED": "Aced", "ACED (device-aware)": "Acedj",
          "ACED robust (abstention + LCB z=1)": "Rob", "ACED: DEJMPS frames only": "AcedDej",
          "Tomography 10% + heralds": "TomoH", "Tomo+heralds 6 pairs": "TomoHSmall", "Tomography 10%": "Tomo",
          "Distimation in-band (W=21)": "Inband", "DEJMPS R=2": "DejTwo", "DEJMPS R=3": "DejThree"}


def realistic():
    rows = load("realistic.json")
    if not rows:
        print("realistic: no data")
        return
    TW = {0.95: "NinetyFive", 0.97: "NinetySeven", 0.98: "NinetyEight"}
    T = {}
    for Ft in TW:
        rs = [r for r in rows if abs(r["F_target"] - Ft) < 1e-9]
        base = {(r["scenario"], r["seed"]): r["goodput"] for r in rs if r["config"] == "Oracle"}
        for c in REAL_ORDER:
            rr = [r for r in rs if r["config"] == c and base.get((r["scenario"], r["seed"]), 0) > 0]
            if not rr:
                continue
            e = {"ratio": boot([r["goodput"] / base[(r["scenario"], r["seed"])] for r in rr], seed=1),
                 "abs": float(np.mean([r["goodput"] for r in rr])), "viol": boot([r["violation"] for r in rr], seed=2),
                 "viol_pair": float(np.mean([r["viol_pair"] for r in rr])), "n": len(rr),
                 "depth": float(np.mean([r["depth"] for r in rr]))}
            T[(Ft, c)] = e
            w = f"Real{TW[Ft]}{REAL_W[c]}"
            M[w + "Ratio"] = pct(e["ratio"][0])
            M[w + "RatioCI"] = pci(e["ratio"])
            M[w + "Viol"] = pct(e["viol"][0], 1)
            M[w + "Abs"] = f"{100 * e['abs']:.1f}"
            M[w + "Depth"] = f"{e['depth']:.2f}"
        # paired: ACED vs tomography+heralds (10% and 2%)
        a = {(r["scenario"], r["seed"]): r["goodput"] for r in rs if r["config"] == "ACED"}
        for c, nm in (("Tomography 10% + heralds", "TomoH"), ("Tomo+heralds 6 pairs", "TomoHSmall"),
                      ("ACED: DEJMPS frames only", "AcedDej"), ("DEJMPS R=3", "DejThree")):
            h = {(r["scenario"], r["seed"]): r["goodput"] for r in rs if r["config"] == c}
            ks = [k for k in a if k in h and base.get(k, 0) > 0]
            if ks:
                ci = boot([(a[k] - h[k]) / base[k] for k in ks], seed=31)
                M[f"Real{TW[Ft]}DiffVs{nm}"] = f"{100 * ci[0]:+.1f}"
                M[f"Real{TW[Ft]}DiffVs{nm}CI"] = f"{100 * ci[1]:+.1f} to {100 * ci[2]:+.1f}"
    lines = []
    for c in REAL_ORDER:
        cells = []
        for Ft in TW:
            e = T.get((Ft, c))
            if not e:
                cells.append("-- & --")
                continue
            vt = f"{100 * e['viol'][0]:.1f}"
            if e["viol"][0] > 0.1:
                vt = r"\textbf{" + vt + "}"
            cells.append(f"{100 * e['abs']:.1f} ({e['ratio'][0]:.2f}) & {vt}")
        lines.append(f"{REAL_TEX[c]} & " + " & ".join(cells) + r" \\")
        if c in ("Oracle (DEJMPS frames)", "ACED: DEJMPS frames only", "Distimation in-band (W=21)"):
            lines.append(r"\addlinespace[2pt]")
    (PAP / "table_real.tex").write_text("\n".join(lines) + "\n")
    M["RealUnits"] = str(T.get((0.97, "ACED"), {}).get("n", ""))
    rob = load("realistic_robust.json")
    if rob:
        ref = {(r["perturbation"], r["family"], r["seed"]): r["goodput"] for r in rob if r["policy"] == "Oracle (true model)"}
        PW = {"device_x1.5": "DevOneH", "hardware_like": "Hw", "pair_corr_0.02": "CorrLow"}
        QW = {"Oracle (true model)": "OrcTrue", "ACED": "Aced", "ACED (device-aware)": "Acedj",
              "ACED + certification 5%": "Cert", "ACED robust, device-aware": "Robj",
              "Tomography 10% + heralds": "TomoH", "DEJMPS R=3": "DejThree"}
        for pert, pw in PW.items():
            for pol, qw in QW.items():
                rr = [r for r in rob if r["perturbation"] == pert and r["policy"] == pol]
                if not rr:
                    continue
                v = boot([r["violation"] for r in rr], seed=7)
                M[f"RealRob{pw}{qw}Viol"] = pct(v[0], 1)
                M[f"RealRob{pw}{qw}ViolCI"] = pci(v, 1)
                M[f"RealRob{pw}{qw}Abs"] = f"{100 * np.mean([r['goodput'] for r in rr]):.1f}"
                M[f"RealRob{pw}{qw}Abst"] = pct(np.mean([r["abstain"] for r in rr]))
                M[f"RealRob{pw}{qw}ViolDeliv"] = pct(pooled_vd(rr))
    print("realistic: ok")


def seqdiag():
    D = load("seq_failure_diagnosis.json")
    if not D:
        return
    a, c = D[0], D[1]
    M["DiagFpost"] = f"{a['F_post_bad']:.3f}"
    M["DiagFtrue"] = f"{a['F_true_bad']:.3f}"
    M["DiagEstBad"] = f"{a['est_err_bad']:.3f}"
    M["DiagEstCov"] = f"{c['est_err_good']:.3f}"
    M["DiagPm"] = f"{a['pm_factor_bad']:.1f}"
    M["DiagViol"] = pct(a["viol"])
    M["DiagViolCov"] = pct(c["viol"])
    print("seqdiag: ok")


def write():
    import re
    for k in M:
        assert k.isalpha(), k
    used = set(re.findall(r"\\nr([A-Za-z]+)", (PAP / "main.tex").read_text() + (PAP / "supplement.tex").read_text()))
    missing = sorted(used - set(M))
    for k in missing:
        M[k] = r"\todo{" + k + "}"
    if missing:
        print("MISSING macros (placeholders):", missing)
    for k in M:
        M[k] = re.sub(r"(?<![\w{^$\\-])-(?=\d)", r"\\ensuremath{-}", str(M[k]))
    txt = "% generated by scripts/make_rev2.py -- do not edit\n" + "".join(
        f"\\newcommand{{\\nr{k}}}{{{v}}}\n" for k, v in sorted(M.items()))
    (PAP / "numbers_rev2.tex").write_text(txt)
    print(f"{len(M)} macros")


if __name__ == "__main__":
    for f in (comp, fisher, drift, hardware, riskneutral, holdout, targets, robust2, budget_alpha, seqdiag, frontier, realistic):
        f()
    write()
