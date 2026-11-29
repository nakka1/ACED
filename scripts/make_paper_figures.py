"""Figures, statistics and LaTeX number macros for the manuscript.

Every number quoted in paper/main.tex is produced here and written to
paper/numbers.tex as a \\newcommand, so the text cannot drift from the data.
Usage: python scripts/make_paper_figures.py [theory,main,budget,sens,seq,ft,hw,physics,calib]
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
sys.path.insert(0, str(ROOT))

from aced.bell import LocalNoise, N_FRAMES, distill_round, undetected_error  # noqa: E402
from aced.theory import (breakeven_undetected_error, fisher_information, herald_curve,  # noqa: E402
                         partner_frame, slot_asymmetry)
sys.path.insert(0, str(Path(__file__).parent))
from make_rev2 import pooled_vd  # noqa: E402

RES = ROOT / "results"
FIG = ROOT / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
NUM = ROOT / "results" / "paper_numbers.json"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "cm",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 6.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "lines.linewidth": 1.2, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "legend.frameon": False,
})
COL1, COL2 = 3.4, 7.0
C = {"Oracle": "#222222", "ACED": "#c0392b", "ACED (device-aware)": "#e67e22", "Tomography 10%": "#2471a3",
     "Probes 10% (Bayesian)": "#17a589", "Disti-Mator plug-in (10%, W=20)": "#7d3c98",
     "Distimation in-band (W=21)": "#a569bd", "ACED, first frame cycled": "#f1948a",
     "DEJMPS R=2": "#7f8c8d", "DEJMPS R=3": "#95a5a6", "Static calibration": "#b7950b"}
NISQ = LocalNoise(p1=1e-3, p2=1e-2, pm=1e-2)
LEG = {"Probes 10% (Bayesian)": "Probe rounds 10%", "Distimation in-band (W=21)": "In-band distimation, W=21",
       "ACED (device-aware)": "ACED, device-aware", "Disti-Mator plug-in (10%, W=20)": "Probe inversion 10%"}


def numbers():
    return json.loads(NUM.read_text()) if NUM.exists() else {}


def save_numbers(upd):
    n = numbers()
    n.update(upd)
    NUM.write_text(json.dumps(n, indent=1, sort_keys=True))


def panel(ax, s):
    ax.text(-0.2, 1.04, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")


def boot_ci(x, n=4000, seed=0, fn=np.mean):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    b = fn(x[rng.integers(0, len(x), size=(n, len(x)))], axis=1)
    return float(fn(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


# ---------------------------------------------------------------------------
# Theory
# ---------------------------------------------------------------------------
def fig_theory():
    fig, axs = plt.subplots(1, 4, figsize=(COL2, 1.75))
    # (a) break-even undetected error
    ax = axs[0]
    F = np.linspace(0.505, 0.999, 300)
    e = np.array([breakeven_undetected_error(f) for f in F])
    ax.fill_between(F, 0, e, color="#d5f5e3", lw=0)
    ax.fill_between(F, e, 1 - F, color="#fadbd8", lw=0)
    ax.plot(F, e, "k", lw=1, label=r"break-even $e^\star(F)$")
    ax.plot(F, (1 - F) / 3, "k--", lw=0.8, label=r"isotropic $(1-F)/3$")
    ax.plot(F, 1 - F, "k:", lw=0.8, label=r"$e_u=1-F$")
    ax.text(0.54, 0.025, "round helps", fontsize=6.5, color="#1e8449")
    ax.text(0.64, 0.2, "round hurts", fontsize=6.5, color="#922b21")
    ax.set_xlabel(r"input fidelity $F$")
    ax.set_ylabel(r"undetected error $e_u$")
    ax.set_xlim(0.5, 1)
    ax.set_ylim(0, 0.36)
    panel(ax, "(a)")

    # (b) Lemma 1: readout breaks the partner-frame symmetry
    ax = axs[1]
    q = np.array([0.88, 0.02, 0.03, 0.07])          # I X Z Y
    pms = np.linspace(0, 0.05, 60)
    shown = set()
    for f in range(N_FRAMES):
        g = partner_frame(f)
        key = tuple(sorted((f, g)))
        if key in shown:
            continue
        shown.add(key)
        m = 2 * pms * (1 - pms)
        an = np.array([slot_asymmetry(q, f, mm) for mm in m])
        num = np.array([distill_round(q, f, LocalNoise(pm=p))[0][0] - distill_round(q, g, LocalNoise(pm=p))[0][0]
                        for p in pms[::6]])
        u = "IXZY"[undetected_error(f)]
        line, = ax.plot(pms * 100, an * 1e3, lw=1.2, label=f"$u={u}$",
                        color={"X": "#1f77b4", "Z": "#d62728", "Y": "#2ca02c"}[u], zorder=3)
        ax.plot(pms[::6] * 100, num * 1e3, "o", ms=2.5, mfc="none", color=line.get_color(), mew=0.7)
    ax.axhline(0, color="0.6", lw=0.4, zorder=1)
    ax.set_xlabel(r"readout error $p_m$ (%)")
    ax.set_ylabel(r"$F_f-F_{f'}$ ($10^{-3}$)")
    ax.legend(loc="lower left", handlelength=1.2)
    panel(ax, "(b)")

    # (c) Proposition 2: herald collapse
    ax = axs[2]
    rng = np.random.default_rng(4)
    noises = [("ideal", LocalNoise(), "#888888"), ("NISQ", NISQ, "#c0392b"),
              ("noisy", LocalNoise(p1=3e-3, p2=3e-2, pm=3e-2, pglob=0.02), "#2471a3")]
    xs = np.linspace(0.5, 1, 200)
    dev = 0.0
    for name, nz, col in noises:
        ax.plot(xs, herald_curve(xs, nz), color=col, lw=1, label=name)
        pts = []
        for _ in range(120):
            qq = rng.dirichlet([6, 1, 1, 1])
            for f in range(N_FRAMES):
                u = undetected_error(f)
                p = distill_round(qq, f, nz)[1]
                pts.append((qq[0] + qq[u], p))
                dev = max(dev, abs(p - herald_curve(qq[0] + qq[u], nz)))
        pts = np.array(pts)
        ax.plot(pts[::3, 0], pts[::3, 1], ".", ms=1.6, color=col, alpha=0.6)
    ax.set_xlabel(r"$x_u=F+e_u$")
    ax.set_ylabel(r"herald probability")
    ax.set_xlim(0.5, 1)
    from matplotlib.lines import Line2D
    ax.legend([Line2D([], [], color=c, lw=1.5) for _, _, c in noises], [n for n, _, _ in noises],
              loc="upper left", handlelength=1.2)
    panel(ax, "(c)")

    # (d) Fisher information per herald
    ax = axs[3]
    xs = np.linspace(0.55, 0.995, 200)
    for name, nz, col in noises:
        ax.semilogy(xs, fisher_information(xs, nz), color=col, lw=1, label=name)
    ax.set_xlabel(r"$x_u$")
    ax.set_ylabel(r"$\mathcal{I}(x_u)$ per herald")
    panel(ax, "(d)")
    fig.subplots_adjust(wspace=0.55)
    fig.savefig(FIG / "fig_theory.pdf")
    plt.close(fig)

    I_nisq = float(fisher_information(np.array([0.9]), NISQ)[0])
    I_ideal = float(fisher_information(np.array([0.9]), LocalNoise())[0])
    m = 2 * NISQ.pm * (1 - NISQ.pm)
    x = 0.9
    pt = (1 - x) * (1 - m) + x * m                      # ZZ-parity error probability of one sacrificed pair
    I_tomo = (1 - 2 * m) ** 2 / (pt * (1 - pt))
    save_numbers({"fisher_tomo_090": I_tomo, "prop2_maxdev": dev, "fisher_nisq_090": I_nisq, "fisher_ideal_090": I_ideal,
                  "breakeven_F090": breakeven_undetected_error(0.9),
                  "breakeven_F095": breakeven_undetected_error(0.95),
                  "breakeven_F080": breakeven_undetected_error(0.8)})
    print("theory: prop2 max deviation", dev, "Fisher(0.9) NISQ", I_nisq)


# ---------------------------------------------------------------------------
# Main synthetic benchmark
# ---------------------------------------------------------------------------
DRIFT = ("slow_drift", "fast_drift", "jumps", "diurnal")
ORDER = ["Oracle", "Oracle (DEJMPS frames)", "ACED", "ACED (device-aware)", "ACED: DEJMPS frames only",
         "ACED: risk-neutral", "ACED: fixed drift step", "Tomography 5%", "Tomography 10%", "Tomography 20%",
         "Tomography 10% (DEJMPS frames)", "Probes 10% (Bayesian)", "Probes 20% (Bayesian)",
         "Disti-Mator plug-in (10%, W=20)", "Disti-Mator plug-in (20%, W=50)", "Distimation in-band (W=21)",
         "Distimation in-band (W=60)", "ACED, first frame cycled", "Static calibration",
         "DEJMPS R=2", "DEJMPS R=3"]


def load(name):
    f = RES / name
    return json.loads(f.read_text()) if f.exists() else None


def ratios(rows, ref="Oracle", scen=DRIFT, key="goodput"):
    """Per-(scenario, seed) goodput ratio to the reference policy."""
    base = {(r["scenario"], r["seed"], r["N"]): r[key] for r in rows if r["policy"] == ref}
    out = defaultdict(dict)
    for r in rows:
        k = (r["scenario"], r["seed"], r["N"])
        if r["scenario"] in scen and k in base and base[k] > 0:
            out[r["policy"]][k] = r[key] / base[k]
    return out


def main_stats(rows):
    rat = ratios(rows)
    viol = defaultdict(dict)
    for r in rows:
        if r["scenario"] in DRIFT:
            viol[r["policy"]][(r["scenario"], r["seed"], r["N"])] = r["violation"]
    table = {}
    aced = rat["ACED"]
    for p in ORDER:
        if p not in rat:
            continue
        keys = sorted(rat[p])
        g = boot_ci([rat[p][k] for k in keys], seed=1)
        v = boot_ci([viol[p][k] for k in keys], seed=2)
        # bootstrap stratified by scenario (resample seeds within each scenario)
        brng = np.random.default_rng(3)
        byS = [[rat[p][k] for k in keys if k[0] == sc] for sc in DRIFT]
        strat = [np.mean([np.mean(brng.choice(x, len(x))) for x in byS if x]) for _ in range(4000)]
        rr = [r for r in rows if r["policy"] == p and r["scenario"] in DRIFT]
        ent = {"ratio": g, "viol": v, "overhead": float(np.mean([r["overhead"] for r in rr])),
               "abs": float(np.mean([r["goodput"] for r in rr])),
               "depth": float(np.mean([r["depth"] for r in rr])), "n": len(keys),
               "est_err": float(np.nanmean([r["est_err"] for r in rr if r["est_err"] is not None]))
               if any(r["est_err"] is not None for r in rr) else None,
               "static_ratio": float(np.mean(list(ratios(rows, scen=("static",))[p].values())))
               if p in ratios(rows, scen=("static",)) else None,
               "per_scenario": {sc: float(np.mean([v_ for k, v_ in rat[p].items() if k[0] == sc]))
                                for sc in DRIFT},
               "ratio_strat_ci": [float(np.percentile(strat, 2.5)), float(np.percentile(strat, 97.5))],
               "viol_per_scenario": {sc: float(np.mean([v_ for k, v_ in viol[p].items() if k[0] == sc]))
                                     for sc in DRIFT},
               "viol_max_run": float(max(viol[p].values())) if viol[p] else None}
        if p != "ACED":
            common = [k for k in keys if k in aced]
            d = np.array([aced[k] - rat[p][k] for k in common])
            if np.any(d != 0):
                ent["wilcoxon_p"] = float(stats.wilcoxon(d, alternative="two-sided").pvalue)
            ent["frac_aced_better"] = float(np.mean(d > 0))
        table[p] = ent
    # Holm adjustment over all comparisons with ACED
    names = [p for p in table if "wilcoxon_p" in table[p]]
    order = sorted(names, key=lambda p: table[p]["wilcoxon_p"])
    m, run = len(order), 0.0
    for k, p in enumerate(order):
        run = max(run, min(1.0, (m - k) * table[p]["wilcoxon_p"]))
        table[p]["holm_p"] = run
    return table


def fmt_pct(x, nd=0):
    return f"{100 * x:.{nd}f}\\%"


def fig_main():
    rows = load("paper_main.json")
    if not rows:
        print("main: no data")
        return
    T = main_stats(rows)
    (RES / "paper_main_stats.json").write_text(json.dumps(T, indent=1))
    # ---- figure: (a) per-scenario ratio, (b) goodput vs violation, (c) time series
    fig = plt.figure(figsize=(COL2, 2.3))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.0, 1.25], wspace=0.42)
    ax = fig.add_subplot(gs[0])
    show = ["ACED", "ACED (device-aware)", "ACED, first frame cycled", "Distimation in-band (W=21)",
            "Tomography 10%", "Probes 10% (Bayesian)", "Static calibration", "DEJMPS R=3"]
    lab = {"slow_drift": "slow", "fast_drift": "fast", "jumps": "jumps", "diurnal": "diurnal"}
    w = 0.8 / len(show)
    rat = ratios(rows)
    for i, p in enumerate(show):
        for j, sc in enumerate(DRIFT):
            vals = [v for k, v in rat[p].items() if k[0] == sc]
            m, lo, hi = boot_ci(vals, seed=j)
            ax.bar(j + (i - len(show) / 2 + 0.5) * w, m, w, color=C.get(p, "#999"),
                   yerr=[[m - lo], [hi - m]], error_kw={"lw": 0.5, "capsize": 0}, label=LEG.get(p, p) if j == 0 else None)
    ax.set_xticks(range(len(DRIFT)))
    ax.set_xticklabels([lab[s] for s in DRIFT])
    ax.set_ylabel("goodput / oracle")
    ax.set_ylim(0, 1.05)
    ax.axhline(1, color="k", lw=0.5, ls=":")
    ax.legend(ncol=2, fontsize=5.2, loc="upper center", bbox_to_anchor=(0.5, -0.16), handlelength=1)
    panel(ax, "(a)")

    ax = fig.add_subplot(gs[1])
    fam = lambda p: ("#222222" if p.startswith("Oracle") else C["ACED"] if p.startswith("ACED") else
                     C["Tomography 10%"] if "Tomo" in p else C["Probes 10% (Bayesian)"] if "Probe" in p else
                     C["Disti-Mator plug-in (10%, W=20)"] if "Disti" in p else "#7f8c8d")
    for i, p in enumerate(ORDER):
        if p == "Oracle" or p not in T:
            continue
        e = T[p]
        x, y = 100 * e["viol"][0], e["ratio"][0]
        ax.errorbar(x, y, xerr=[[100 * (e["viol"][0] - e["viol"][1])], [100 * (e["viol"][2] - e["viol"][0])]],
                    yerr=[[y - e["ratio"][1]], [e["ratio"][2] - y]], fmt="o", ms=2.6, color=fam(p), lw=0.5,
                    capsize=0, mfc=fam(p) if p in ("ACED", "ACED (device-aware)") else "white", mew=0.7)
        ax.annotate(str(i + 1), (x, y), xytext=(2.5, 1.5), textcoords="offset points", fontsize=5.2,
                    color=fam(p))
    ax.axvline(10, color="k", lw=0.5, ls="--")
    ax.text(11, 0.04, r"$\delta$", fontsize=7)
    ax.set_xlim(-2, 65)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("violation rate (%)")
    ax.set_ylabel("goodput / oracle")
    panel(ax, "(b)")

    ax = fig.add_subplot(gs[2])
    ser = {r["policy"]: r["series"] for r in rows if r.get("series") and r["scenario"] == "jumps"}
    t = np.arange(len(ser["ACED"]["F_out"]))
    for p, col, lw in (("Oracle", "#222222", 0.8), ("ACED", C["ACED"], 0.8)):
        F = np.array(ser[p]["F_out"])
        ax.plot(t, F, color=col, lw=lw, label=p)
    ax.axhline(0.95, color="k", lw=0.5, ls="--")
    ax.set_ylim(0.9, 1.0)
    ax.set_xlabel("epoch")
    ax.set_ylabel(r"delivered $F$")
    ax2 = ax.twinx()
    ax2.step(t, ser["ACED"]["depth"], color="#7f8c8d", lw=0.5, where="mid", alpha=0.8)
    ax2.set_ylim(0, 8)
    ax2.set_yticks([1, 2, 3])
    ax2.set_ylabel("ACED depth", color="#7f8c8d", fontsize=7)
    ax2.tick_params(axis="y", colors="#7f8c8d", labelsize=6)
    ax.legend(loc="lower left", fontsize=6)
    panel(ax, "(c)")
    fig.savefig(FIG / "fig_main.pdf")
    plt.close(fig)

    # ---- numbers
    a, t10, dm = T["ACED"], T["Tomography 10%"], T["Disti-Mator plug-in (10%, W=20)"]
    upd = {"main_n_units": a["n"], "main_seeds": len({r["seed"] for r in rows}), "main_n_comparisons": len(T) - 1}
    for key, p in (("aced", "ACED"), ("acedj", "ACED (device-aware)"), ("tomo", "Tomography 10%"),
                   ("tomo5", "Tomography 5%"), ("tomo20", "Tomography 20%"), ("probe", "Probes 10% (Bayesian)"),
                   ("probe20", "Probes 20% (Bayesian)"), ("disti", "Disti-Mator plug-in (10%, W=20)"),
                   ("disti2", "Disti-Mator plug-in (20%, W=50)"), ("static", "Static calibration"),
                   ("dej2", "DEJMPS R=2"), ("dej3", "DEJMPS R=3"), ("orcdej", "Oracle (DEJMPS frames)"),
                   ("ablD", "ACED: DEJMPS frames only"), ("ablN", "ACED: risk-neutral"),
                   ("ablS", "ACED: fixed drift step"), ("tomoD", "Tomography 10% (DEJMPS frames)"),
                   ("dib1", "Distimation in-band (W=21)"), ("dib2", "Distimation in-band (W=60)"),
                   ("acyc", "ACED, first frame cycled")):
        if p in T:
            upd[f"main_{key}_ratio"] = T[p]["ratio"]
            upd[f"main_{key}_viol"] = T[p]["viol"]
            upd[f"main_{key}_static"] = T[p]["static_ratio"]
            upd[f"main_{key}_p"] = T[p].get("holm_p")
            upd[f"main_{key}_p_raw"] = T[p].get("wilcoxon_p")
            upd[f"main_{key}_strat"] = T[p].get("ratio_strat_ci")
            upd[f"main_{key}_violscen"] = T[p].get("viol_per_scenario")
            upd[f"main_{key}_violmax"] = T[p].get("viol_max_run")
            upd[f"main_{key}_better"] = T[p].get("frac_aced_better")
            upd[f"main_{key}_esterr"] = T[p]["est_err"]
            upd[f"main_{key}_depth"] = T[p]["depth"]
    from aced.link import SCENARIOS
    Fs = np.concatenate([SCENARIOS[sc].generate(seed)[:, 0] for sc in SCENARIOS for seed in range(upd["main_seeds"])])
    upd["raw_F_min"], upd["raw_F_max"] = float(Fs.min()), float(Fs.max())
    upd["raw_F_p05"], upd["raw_F_p95"] = float(np.percentile(Fs, 5)), float(np.percentile(Fs, 95))
    fj = [r["violation"] for r in rows if r["policy"] == "ACED" and r["scenario"] in ("fast_drift", "jumps")]
    upd["aced_viol_fastjumps"] = float(np.mean(fj))
    upd["aced_epoch_ms"] = float(np.mean([r["runtime_s"] for r in rows if r["policy"] == "ACED"]) / 400 * 1e3)
    save_numbers(upd)
    print(json.dumps({p: [round(e["ratio"][0], 3), round(e["viol"][0], 3), e.get("wilcoxon_p")]
                      for p, e in T.items()}, indent=0))


def fig_calib():
    rows = load("paper_main.json")
    if not rows:
        return
    fig, axs = plt.subplots(1, 2, figsize=(COL1, 1.7), gridspec_kw={"wspace": 0.5})
    edges = np.array([0.9, 0.92, 0.94, 0.96, 0.98, 0.99, 1.0001])
    upd = {}
    brng = np.random.default_rng(21)
    plot_pols = {"ACED", "ACED + LCB (z=1.645)", "Tomography 10%"}
    cols = {"ACED + LCB (z=1.645)": "#1e8449"}
    for p, key in (("ACED", "aced"), ("ACED (device-aware)", "acedj"), ("Tomography 10%", "tomo"),
                   ("Probes 10% (Bayesian)", "probe"), ("ACED + LCB (z=1)", "lcbone"),
                   ("ACED + LCB (z=1.645)", "lcbtwo"), ("ACED robust (abstention + LCB z=1)", "robust")):
        runs = [(np.array(r["p_ok"]), np.array(r["ok"]), r["scenario"]) for r in rows
                if r["policy"] == p and "p_ok" in r and r["scenario"] in DRIFT and len(r["p_ok"])]
        if not runs:
            continue
        P = np.concatenate([x[0] for x in runs])
        O = np.concatenate([x[1] for x in runs])
        idx = np.digitize(P, edges) - 1
        xs, ys, lo, hi = [], [], [], []
        for b in range(len(edges) - 1):
            m = idx == b
            if m.sum() < 50:
                continue
            xs.append(P[m].mean())
            ys.append(O[m].mean())
            # run-level (cluster) bootstrap: epochs within a run are correlated
            bs = []
            for _ in range(500):
                pick = [runs[i] for i in brng.integers(0, len(runs), len(runs))]
                pp = np.concatenate([x[0] for x in pick])
                oo = np.concatenate([x[1] for x in pick])
                mm = (np.digitize(pp, edges) - 1) == b
                if mm.any():
                    bs.append(oo[mm].mean())
            lo.append(np.percentile(bs, 2.5))
            hi.append(np.percentile(bs, 97.5))
        if p in plot_pols:
            col = cols.get(p, C.get(p))
            axs[0].errorbar(xs, ys, yerr=[np.array(ys) - lo, np.array(hi) - ys], fmt="o-", ms=2.5, lw=0.8,
                            color=col, capsize=0, elinewidth=0.6, label=LEG.get(p, p))
            axs[1].hist(P, bins=np.linspace(0.5, 1, 26), histtype="step", color=col, density=True, lw=0.8)
        upd[f"calib_{key}_pred"] = float(P.mean())
        upd[f"calib_{key}_emp"] = float(O.mean())
        upd[f"calib_{key}_brier"] = float(np.mean((P - O) ** 2))
        upd[f"calib_{key}_frac_infeasible"] = float(np.mean(P < 0.9))
        top = P >= 0.99
        upd[f"calib_{key}_top_pred"] = float(P[top].mean()) if top.any() else None
        upd[f"calib_{key}_top_emp"] = float(O[top].mean()) if top.any() else None
        upd[f"calib_{key}_top_frac"] = float(top.mean())
        if xs:
            upd[f"calib_{key}_top_ci"] = [float(lo[-1]), float(hi[-1])]
        mid = (P >= 0.9) & (P < 0.99)
        upd[f"calib_{key}_mid_pred"] = float(P[mid].mean()) if mid.any() else None
        upd[f"calib_{key}_mid_emp"] = float(O[mid].mean()) if mid.any() else None
        upd[f"calib_{key}_emp_feasible"] = float(O[P >= 0.9].mean()) if (P >= 0.9).any() else None
        upd[f"calib_{key}_by_scenario"] = {sc: [float(np.concatenate([x[0] for x in runs if x[2] == sc]).mean()),
                                                float(np.concatenate([x[1] for x in runs if x[2] == sc]).mean())]
                                           for sc in DRIFT}
    axs[0].plot([0.88, 1], [0.88, 1], "k:", lw=0.6)
    axs[0].set_xlim(0.895, 1.002)
    axs[0].set_ylim(0.895, 1.002)
    axs[0].set_xlabel(r"predicted $\hat P_{\rm ok}$")
    axs[0].set_ylabel("observed frequency")
    axs[0].legend(fontsize=4.6, loc="lower right")
    axs[1].axvline(0.9, color="k", lw=0.5, ls="--")
    axs[1].set_xlabel(r"$\hat P_{\rm ok}$ of chosen action")
    axs[1].set_ylabel("density")
    axs[1].set_yscale("log")
    panel(axs[0], "(a)")
    panel(axs[1], "(b)")
    fig.savefig(FIG / "fig_calib.pdf")
    plt.close(fig)
    save_numbers(upd)
    print("calib", {k: v for k, v in upd.items() if "by_scenario" not in k})


# ---------------------------------------------------------------------------
# Pair budget and tracking
# ---------------------------------------------------------------------------
def drift_sigma(scen, seeds=4):
    """RMS per-epoch change of x_u (averaged over u) in a scenario."""
    from aced.link import SCENARIOS
    out = []
    for seed in range(seeds):
        q = SCENARIOS[scen].generate(seed)
        for u in (1, 2, 3):
            x = q[:, 0] + q[:, u]
            out.append(np.sqrt(np.mean(np.diff(x) ** 2)))
    return float(np.mean(out))


def fig_budget():
    rows = load("paper_budget.json")
    if not rows:
        print("budget: no data")
        return
    from aced.theory import tracking_rmse
    pols = ["ACED", "ACED (device-aware)", "Tomography 10%", "Probes 10% (Bayesian)"]
    scens = sorted({r["scenario"] for r in rows})
    Ns = sorted({r["N"] for r in rows})
    rat = ratios(rows, scen=tuple(scens))
    fig, axs = plt.subplots(1, 2, figsize=(COL1, 1.7), gridspec_kw={"wspace": 0.55})
    upd = {}
    for p in pols:
        m = [boot_ci([v for k, v in rat[p].items() if k[2] == N], seed=N) for N in Ns]
        axs[0].errorbar(Ns, [x[0] for x in m], yerr=[[x[0] - x[1] for x in m], [x[2] - x[0] for x in m]],
                        color=C.get(p), marker="o", ms=2.2, lw=0.8, capsize=0, label=p)
        for N, x in zip(Ns, m):
            upd[f"budget_{p}_{N}"] = x
    axs[0].set_xscale("log", base=2)
    axs[0].set_xlabel(r"pairs per epoch $N$")
    axs[0].set_ylabel("goodput / oracle")
    axs[0].set_ylim(0, 1.02)
    axs[0].legend(fontsize=4.8, loc="lower right")
    panel(axs[0], "(a)")
    # tracking error vs N (ACED), per scenario, with the PCRB scaling
    ax = axs[1]
    I = float(fisher_information(np.array([0.9]), NISQ)[0])
    slopes = {}
    for sc, ls in zip(scens, ("-", "--", ":")):
        e = [np.nanmean([r["est_err"] for r in rows if r["policy"] == "ACED" and r["scenario"] == sc
                         and r["N"] == N and r["est_err"] is not None]) for N in Ns]
        ax.loglog(Ns, e, ls, color=C["ACED"], marker="o", ms=2, lw=0.8, label=sc.replace("_", " "))
        sl = np.polyfit(np.log(Ns), np.log(e), 1)[0]
        slopes[sc] = float(sl)
        sig = drift_sigma(sc)
        b = [tracking_rmse(sig, N / 2, I) for N in Ns]
        ax.loglog(Ns, b, ls, color="#555555", lw=0.6)
        upd[f"budget_sigma_{sc}"] = sig
        upd[f"budget_bound_{sc}_256"] = float(tracking_rmse(sig, 128, I))
        upd[f"budget_esterr_{sc}_256"] = float(e[Ns.index(256)]) if 256 in Ns else None
    ax.set_xlabel(r"$N$")
    ax.set_ylabel("tracking error")
    ax.legend(fontsize=5, loc="lower left")
    panel(ax, "(b)")
    fig.savefig(FIG / "fig_budget.pdf")
    plt.close(fig)
    upd["budget_slopes"] = slopes
    save_numbers(upd)
    print("budget slopes", slopes)


# ---------------------------------------------------------------------------
# Sensitivity
# ---------------------------------------------------------------------------
def table_sens():
    rows = load("paper_sensitivity.json")
    if not rows:
        print("sens: no data")
        return
    base = {(r["scenario"], r["seed"]): r["goodput"] for r in rows if r["exp"] == "sens:ref"}
    groups = defaultdict(list)
    for r in rows:
        if r["exp"] == "sens:ref":
            continue
        val = float(r["override"].split(":")[-1].strip(" }"))
        groups[(r["exp"][5:], val)].append(r)
    label = {"delta": r"risk level $\delta$", "particles": r"particles $K$", "plan samples": r"plan samples $M$",
             "rejuvenation": "rejuvenation", "fixed step": "fixed drift step"}
    default = {"delta": 0.1, "particles": 1000, "plan samples": 128, "rejuvenation": 0.01}
    order = ["delta", "particles", "plan samples", "rejuvenation", "fixed step"]
    lines, out = [], {}
    for name in order:
        vals = sorted(v for (nm, v) in groups if nm == name)
        for i, val in enumerate(vals):
            rr = groups[(name, val)]
            ratio = [r["goodput"] / base[(r["scenario"], r["seed"])] for r in rr if base.get((r["scenario"], r["seed"]))]
            g = boot_ci(ratio, seed=3)
            v = boot_ci([r["violation"] for r in rr], seed=4)
            out[f"{name}={val:g}"] = {"ratio": g, "viol": v, "n": len(rr)}
            vs = f"{val:g}" + ("$^*$" if default.get(name) == val else "")
            lines.append(f"{label[name] if i == 0 else ''} & {vs} & {g[0]:.2f} [{g[1]:.2f}, {g[2]:.2f}] & "
                         f"{100 * v[0]:.1f} \\\\")
        lines.append(r"\addlinespace[2pt]")
    (ROOT / "paper" / "table_sens.tex").write_text("\n".join(lines[:-1]) + "\n")
    save_numbers({"sens": out, "sens_n_runs": len(rows)})
    print("\n".join(lines))


# ---------------------------------------------------------------------------
# Physics outside the model (density-matrix truth) and fault tolerance
# ---------------------------------------------------------------------------
def table_physics():
    d = load("physics_stress.json")
    if not d:
        return
    ol = d["open_loop"]
    upd = {"phys_coherent_dF": max(ol["coherent"]["dF"], ol["coherent"]["dp"]), "phys_coherent_dp": ol["coherent"]["dp"],
           "phys_coherent_n": ol["coherent"]["n"]}
    for g, v in ol["damping"].items():
        upd[f"phys_damp_{g}_dF"] = v["dF"]
        upd[f"phys_damp_{g}_dp"] = v["dp"]
        upd[f"phys_damp_{g}_dFmed"] = v.get("dF_median")
    cl = defaultdict(list)
    for r in d["closed_loop"]:
        cl[r["policy"]].append(r)
    base = {(r["scenario"], r["seed"]): r["goodput"] for r in d["closed_loop"] if r["policy"] == "Oracle (Pauli model)"}
    lines = []
    for p, rr in cl.items():
        g = np.mean([r["goodput"] for r in rr])
        v = np.mean([r["violation"] for r in rr])
        rat = np.mean([r["goodput"] / base[(r["scenario"], r["seed"])] for r in rr])
        vb = boot_ci([r["violation"] for r in rr], seed=9)
        upd[f"phys_cl_{p}"] = {"goodput": float(g), "viol": float(v), "ratio": float(rat), "n": len(rr),
                               "viol_ci": vb, "viol_max": float(max(r["violation"] for r in rr))}
        lines.append(f"{p} & {rat:.2f} & {100 * v:.1f} \\\\")
    upd["phys_gamma"] = d["closed_loop_gamma"]
    (ROOT / "paper" / "table_physics.tex").write_text("\n".join(lines) + "\n")
    save_numbers(upd)
    print("\n".join(lines))


def table_ft():
    d = load("ft_analysis.json")
    if not d:
        return
    lines = []
    upd = {"ft_assumptions": d["assumptions"]}
    for link in ("Z-biased", "Y-biased", "anisotropic", "Werner"):
        e = d["ideal"][link]
        cells = []
        for tgt in ("1e-04", "1e-06", "1e-10"):
            a, dj, bb = (e[s]["cost_to"][tgt] for s in ("adaptive", "dejmps", "bbpssw"))
            f = lambda c: r"$\infty$" if not np.isfinite(c[0]) else f"{c[0]:.1f} ({c[1]})"
            cells.append(f"{f(a)} & {f(dj)}")
        lines.append(f"{link} & " + " & ".join(cells) + r" \\")
        upd[f"ft_kappa_{link}"] = {s: e[s]["kappa"] for s in ("adaptive", "dejmps")}
    (ROOT / "paper" / "table_ft.tex").write_text("\n".join(lines) + "\n")
    # logical regime: smallest distance reaching each target, and its cost
    L = d["logical"]
    out = {}
    for link in L:
        for sch in ("adaptive", "dejmps", "bbpssw"):
            for tgt in ("1e-04", "1e-06", "1e-08"):
                best = None
                for dd, x in sorted(L[link][sch]["per_d"].items(), key=lambda kv: int(kv[0])):
                    c = x["cost_to"][tgt]
                    if np.isfinite(c[0]):
                        best = (int(dd), c[0], c[1])
                        break
                out[f"{link}|{sch}|{tgt}"] = best
    upd["ft_logical_min_d"] = out
    upd["ft_bbpssw_floor_d27"] = L["anisotropic"]["bbpssw"]["per_d"]["27"]["floor"]
    upd["ft_aniso_d9"] = {s: L["anisotropic"][s]["per_d"]["9"]["cost_to"]["1e-04"] for s in ("adaptive", "dejmps")}
    save_numbers(upd)
    print("\n".join(lines))


# ---------------------------------------------------------------------------
# LaTeX macros and tables
# ---------------------------------------------------------------------------
def _sci(x, nd=0):
    if x is None or not np.isfinite(x):
        return r"\todo{n/a}"
    if x == 0:
        return "0"
    e = int(np.floor(np.log10(abs(x))))
    m = x / 10 ** e
    return (f"\\ensuremath{{{m:.{nd}f}\\times10^{{{e}}}}}" if nd or round(m) != 1
            else f"\\ensuremath{{10^{{{e}}}}}")


def _pct(x, nd=0):
    return r"\todo{n/a}" if x is None else f"{100 * x:.{nd}f}\\%"


def _p(pv):
    if pv is None:
        return "--"
    return _sci(pv, 0) if pv < 1e-3 else f"{pv:.3f}"


POLICY_TEX = {"Oracle": "Oracle (state known)", "Oracle (DEJMPS frames)": "Oracle, DEJMPS frames only",
              "ACED": r"\ACED{}", "ACED (device-aware)": r"\ACED{}, device-aware",
              "ACED: DEJMPS frames only": r"\ACED{}, DEJMPS frames only", "ACED: risk-neutral": r"\ACED{}, risk-neutral planner",
              "ACED: fixed drift step": r"\ACED{}, fixed drift step", "Tomography 5%": r"Tomography 5\%",
              "Tomography 10%": r"Tomography 10\%", "Tomography 20%": r"Tomography 20\%",
              "Tomography 10% (DEJMPS frames)": r"Tomography 10\%, DEJMPS frames", "Probes 10% (Bayesian)": r"Probe rounds 10\%",
              "Probes 20% (Bayesian)": r"Probe rounds 20\%", "Disti-Mator plug-in (10%, W=20)": r"Probe inversion 10\%, $W{=}20$",
              "Disti-Mator plug-in (20%, W=50)": r"Probe inversion 20\%, $W{=}50$",
              "Distimation in-band (W=21)": r"In-band distimation, $W{=}21$",
              "Distimation in-band (W=60)": r"In-band distimation, $W{=}60$",
              "ACED, first frame cycled": r"\ACED{}, first frame cycled",
              "Static calibration": "Static calibration", "DEJMPS R=2": "DEJMPS, $R=2$", "DEJMPS R=3": "DEJMPS, $R=3$"}


def write_tex():
    n = numbers()
    T = load("paper_main_stats.json") or {}
    lines = []
    for i, p in enumerate(ORDER):
        if p not in T:
            continue
        e = T[p]
        r, v = e["ratio"], e["viol"]
        better = e.get("frac_aced_better")
        pv = e.get("holm_p")
        wtxt = "--" if p == "ACED" else f"{_p(pv)} ({round(48 * (1 - better)) if better is not None else '--'})"
        sac = f"{100 * e['overhead']:.1f}" if e["overhead"] > 0 else "0"
        row = (f"{i + 1} & {POLICY_TEX[p]} & {sac} & {100 * e.get('abs', np.nan):.1f} & {r[0]:.2f} [{r[1]:.2f}, {r[2]:.2f}] & "
               f"{100 * v[0]:.1f} [{100 * v[1]:.1f}, {100 * v[2]:.1f}] & {wtxt} \\\\")
        lines.append(row)
        if p in ("Oracle (DEJMPS frames)", "ACED: fixed drift step", "Tomography 10% (DEJMPS frames)", "Probes 20% (Bayesian)",
                 "Disti-Mator plug-in (20%, W=50)", "ACED, first frame cycled"):
            lines.append(r"\addlinespace[2pt]")
    (ROOT / "paper" / "table_main.tex").write_text("\n".join(lines) + "\n")

    def g(k, d=None):
        return n.get(k, d)

    def rt(k):
        v = g(k)
        return _pct(v[0]) if v else r"\todo{n/a}"

    def ci(k):
        v = g(k)
        return f"{100 * v[1]:.0f}--{100 * v[2]:.0f}\\%" if v else r"\todo{n/a}"

    def vi(k):
        v = g(k)
        return _pct(v[0], 1) if v else r"\todo{n/a}"

    M = {
        "PropTwoMaxDev": _sci(g("prop2_maxdev")), "BreakEvenEighty": f"{g('breakeven_F080', 0):.3f}",
        "BreakEvenNinety": f"{g('breakeven_F090', 0):.3f}", "FisherNISQ": f"{g('fisher_nisq_090', 0):.1f}",
        "FisherTomo": f"{g('fisher_tomo_090', 0):.1f}", "CoherentMaxDev": _sci(g("phys_coherent_dF")),
        "MainUnits": str(g("main_n_units", "")), "MainSeeds": str(g("main_seeds", "")),
        "NumComparisons": str(g("main_n_comparisons", "")),
        "AcedEpochMs": f"{g('aced_epoch_ms', 0):.0f}",
        "AcedViolFastJumps": _pct(g("aced_viol_fastjumps"), 1),
        "RawFmin": f"{g('raw_F_min', 0):.2f}", "RawFmax": f"{g('raw_F_max', 0):.2f}",
    }
    for key, name in (("aced", "Aced"), ("acedj", "Acedj"), ("tomo", "Tomo"), ("tomo5", "TomoFive"),
                      ("tomo20", "TomoTwenty"), ("probe", "Probe"), ("probe20", "ProbeTwenty"), ("disti", "Disti"),
                      ("disti2", "DistiTwo"), ("static", "Static"), ("dej2", "DejTwo"), ("dej3", "DejThree"),
                      ("orcdej", "OrcDej"), ("ablD", "AblD"), ("ablN", "AblN"), ("ablS", "AblS"), ("tomoD", "TomoD"),
                      ("dib1", "InbandShort"), ("dib2", "InbandLong"), ("acyc", "AcedCycled")):
        M[f"{name}Ratio"] = rt(f"main_{key}_ratio")
        M[f"{name}RatioCI"] = ci(f"main_{key}_ratio")
        M[f"{name}Viol"] = vi(f"main_{key}_viol")
        M[f"{name}P"] = _p(g(f"main_{key}_p"))
        sc_ = g(f"main_{key}_strat")
        M[f"{name}RatioStratCI"] = f"{100 * sc_[0]:.0f}--{100 * sc_[1]:.0f}\\%" if sc_ else r"\todo{n/a}"
        vs_ = g(f"main_{key}_violscen")
        if vs_:
            M[f"{name}ViolScenMin"] = _pct(min(vs_.values()), 1)
            M[f"{name}ViolScenMax"] = _pct(max(vs_.values()), 1)
        vm_ = g(f"main_{key}_violmax")
        M[f"{name}ViolMaxRun"] = _pct(vm_, 1) if vm_ is not None else "--"
        st = g(f"main_{key}_static")
        M[f"{name}StaticRatio"] = _pct(st) if st is not None else r"\todo{n/a}"
        be = g(f"main_{key}_better")
        M[f"{name}Better"] = str(round(48 * be)) if be is not None else "--"
        M[f"{name}Wins"] = str(round(48 * (1 - be))) if be is not None else "--"
        ee = g(f"main_{key}_esterr")
        M[f"{name}EstErr"] = f"{ee:.3f}" if ee is not None else "--"
    for key, name in (("aced", "Aced"), ("acedj", "Acedj"), ("tomo", "Tomo"), ("probe", "Probe")):
        M[f"Calib{name}Pred"] = _pct(g(f"calib_{key}_pred"), 1)
        M[f"Calib{name}Emp"] = _pct(g(f"calib_{key}_emp"), 1)
        M[f"Calib{name}Brier"] = f"{g(f'calib_{key}_brier', 0):.3f}"
        M[f"Calib{name}Infeasible"] = _pct(g(f"calib_{key}_frac_infeasible"), 1)
    for key, nm in (("aced", "Aced"),):
        M[f"Calib{nm}TopPred"] = _pct(g(f"calib_{key}_top_pred"), 1)
        M[f"Calib{nm}TopEmp"] = _pct(g(f"calib_{key}_top_emp"), 1)
        M[f"Calib{nm}TopFrac"] = _pct(g(f"calib_{key}_top_frac"))
        M[f"Calib{nm}MidPred"] = _pct(g(f"calib_{key}_mid_pred"), 1)
        M[f"Calib{nm}MidEmp"] = _pct(g(f"calib_{key}_mid_emp"), 1)
    rr_ = lambda k: (g(f"main_{k}_ratio") or [np.nan])[0]
    M["FrameLossOrc"] = _pct(1 - rr_("orcdej"))
    M["FrameLossAced"] = _pct(1 - rr_("ablD") / rr_("aced"))
    M["FrameLossTomo"] = _pct(1 - rr_("tomoD") / rr_("tomo"))
    bsc = g("calib_aced_by_scenario") or {}
    if bsc:
        gaps = {sc: v[0] - v[1] for sc, v in bsc.items()}
        M["CalibScenGapMax"] = f"{100 * max(abs(x) for x in gaps.values()):.1f}"
        M["CalibScenWorst"] = max(gaps, key=lambda k: abs(gaps[k])).replace("_", " ")
    tci = g("calib_aced_top_ci")
    if tci:
        M["CalibAcedTopCI"] = f"{100 * tci[0]:.1f}--{100 * tci[1]:.1f}\\%"
    M["FramesThreeMin"] = _pct(g("frames3_min"))
    M["FramesThreeMax"] = _pct(g("frames3_max"))
    M["FramesThreeDejmps"] = _pct(g("frames3_dejmps"))
    # physics
    for gam, nm in (("0.01", "One"), ("0.03", "Three"), ("0.1", "Ten")):
        M[f"Damp{nm}dF"] = f"{g(f'phys_damp_{gam}_dF', 0):.3f}"
        M[f"Damp{nm}dFmed"] = f"{g(f'phys_damp_{gam}_dFmed', 0):.4f}"
    for p, nm in (("Oracle (Pauli model)", "Orc"), ("ACED", "Aced"), ("Tomography 10%", "Tomo"),
                  ("Oracle + margin 0.005", "OrcM"), ("ACED + margin 0.005", "AcedM")):
        v = g(f"phys_cl_{p}")
        M[f"Phys{nm}Viol"] = _pct(v["viol"], 1) if v else r"\todo{n/a}"
        M[f"Phys{nm}Ratio"] = f"{v['ratio']:.2f}" if v else r"\todo{n/a}"
        if v and "viol_ci" in v:
            M[f"Phys{nm}ViolCI"] = f"{100 * v['viol_ci'][1]:.0f}--{100 * v['viol_ci'][2]:.0f}\\%"
            M[f"Phys{nm}ViolMax"] = _pct(v["viol_max"])
            M["PhysRuns"] = str(v["n"])
    # SeQUeNCe (validation run + paper sweep)
    vh = load("validation_headline.json") or {}
    M["SeqOpenLoop"] = _sci(vh.get("ol_noage_maxdF"), 0)
    M["SeqOpenLoopAge"] = f"{vh.get('ol_age_maxdF_storage', float('nan')):.4f}"
    M["SeqOpenLoopNoStorage"] = f"{vh.get('ol_age_maxdF_noage', float('nan')):.3f}"
    M["SeqHeraldZmax"] = f"{vh.get('herald_z_max', float('nan')):.1f}"
    sq = g("seq") or {}
    for reg, R in (("benign", "Benign"), ("ageing", "Ageing")):
        for p, nm in (("ACED", "Aced"), ("ACED self-calibrating", "Acedj"), ("Tomography 10%", "Tomo"),
                      ("Oracle (raw state known)", "Orc"), ("Omniscient until-target (DEJMPS)", "Omni"),
                      ("ACED without storage model", "NoStorage"), ("ACED wrong gate-noise structure", "WrongGate"),
                      ("DEJMPS R=2", "DejTwo"), ("DEJMPS R=3", "DejThree"), ("Tomography 10% + heralds", "TomoH"),
                      ("ACED robust, device-aware", "Robj"), ("ACED self-calibrating, floor", "Floor"),
                      ("ACED robust, device-aware, floor", "RobFloor"), ("ACED self-calibrating, one-epoch delay", "Delay"),
                      ("ACED self-calibrating, coverage 1/5", "Cov")):
            v = sq.get(f"seqcl|{reg}|{p}")
            if v:
                M[f"Seq{nm}Rate{R}"] = f"{v['rate_hz']:.0f}"
                M[f"Seq{nm}Viol{R}"] = _pct(v["viol"], 1)
                if "viol_ci" in v:
                    M[f"Seq{nm}ViolCI{R}"] = f"{100 * v['viol_ci'][0]:.0f}--{100 * v['viol_ci'][1]:.0f}\\%"
                    M[f"Seq{nm}ViolMaxRun{R}"] = _pct(v["viol_max_run"])
        for nm, tag in (("acedj", "Acedj"), ("robj", "Robj"), ("aced", "Aced"), ("acedjvsh", "AcedjVsTomoH"),
                        ("floor", "Floor"), ("floorvsh", "FloorVsTomoH"), ("delay", "Delay"), ("delayvsj", "DelayVsAcedj"),
                        ("cov", "Cov"), ("covvsj", "CovVsAcedj")):
            gg = sq.get(f"seqgain|{reg}|{nm}")
            if gg:
                M[f"SeqPairGain{tag}{R}"] = _pct(gg["gain"][0])
                M[f"SeqPairGainSigned{tag}{R}"] = f"{100 * gg['gain'][0]:+.0f}\\%"
                M[f"SeqPairGainCISigned{tag}{R}"] = f"{100 * gg['gain'][1]:+.0f} to {100 * gg['gain'][2]:+.0f}\\%"
                M[f"SeqPairGainCI{tag}{R}"] = f"{100 * gg['gain'][1]:.0f}--{100 * gg['gain'][2]:.0f}\\%"
                M[f"SeqPairWins{tag}{R}"] = f"{gg['wins']}/{gg['n']}"
        a, t = sq.get(f"seqcl|{reg}|ACED self-calibrating"), sq.get(f"seqcl|{reg}|Tomography 10%")
        o = sq.get(f"seqcl|{reg}|Oracle (raw state known)")
        if a and t:
            M[f"SeqGain{R}"] = _pct(a["rate_hz"] / t["rate_hz"] - 1)
        if a and o:
            M[f"SeqAcedjOfOrc{R}"] = _pct(a["rate_hz"] / o["rate_hz"])
    se = g("sens") or {}
    for key, nm in (("delta=0.02", "DeltaMin"), ("delta=0.2", "DeltaMax"), ("delta=0.05", "DeltaLow"),
                    ("rejuvenation=0", "NoRejuv"), ("rejuvenation=0.05", "HighRejuv"),
                    ("fixed step=0.02", "StepSmall"), ("fixed step=0.15", "StepLarge"),
                    ("particles=300", "FewParticles"), ("plan samples=32", "FewPlan")):
        if key in se:
            M[f"Sens{nm}Ratio"] = _pct(se[key]["ratio"][0])
            M[f"Sens{nm}Viol"] = _pct(se[key]["viol"][0], 1)
    M["SensSeeds"] = str(len({r["seed"] for r in (load("paper_sensitivity.json") or [])}))
    if "delta=0.1" in se:
        M["SensDefaultRatio"] = _pct(se["delta=0.1"]["ratio"][0])
        M["SensDefaultViol"] = _pct(se["delta=0.1"]["viol"][0], 1)
    VN = {"ACED": "Base", "ACED + abstention": "Abst", "ACED + LCB (z=1)": "LcbOne", "ACED + LCB (z=1.645)": "LcbTwo",
          "ACED + LCB (z=1), M=512": "LcbBig", "ACED robust (abstention + LCB z=1)": "Robust",
          "ACED + frame coverage (1/20)": "CovTwenty", "ACED + frame coverage (1/5)": "CovFive",
          "ACED, first frame cycled": "Cyc", "ACED + periodic tomography": "PerTomo",
          "Tomography 10% + heralds": "TomoH", "Tomography 10%": "TomoPlain",
          "ACED: one-epoch planning delay": "Delay", "ACED: risk-neutral": "Rn", "ACED: risk-neutral, M=512": "RnBig",
          "ACED: risk-neutral, R>=1": "RnDeep", "ACED: Thompson sampling": "Thompson", "ACED: fixed drift step": "FixStep",
          "EKF + chance planner (step 0.05)": "Ekf"}
    for p_, e in (g("variants") or {}).items():
        nm = "Var" + VN[p_]
        M[nm + "Ratio"] = _pct(e["ratio"][0], 1)
        M[nm + "RatioR"] = _pct(e["ratio"][0])
        M[nm + "Viol"] = _pct(e["viol"][0], 1)
        M[nm + "Abst"] = _pct(e["abstain"], 1) if e["abstain"] is not None else "--"
        M[nm + "ViolMax"] = _pct(e["violmax"], 1)
        if "xerr_meas" in e:
            M[nm + "XMeas"] = f"{e['xerr_meas']:.4f}"
            M[nm + "XUnmeas"] = f"{e['xerr_unmeas']:.4f}"
            M[nm + "XRatio"] = f"{e['xerr_unmeas'] / e['xerr_meas']:.1f}"
        if "diff" in e:
            d = e["diff"]
            M[nm + "Diff"] = f"{100 * d[0]:+.1f}"
            lo_, hi_ = sorted([abs(100 * d[1]), abs(100 * d[2])])
            M[nm + "DiffAbs"] = f"{abs(100 * d[0]):.1f}"
            M[nm + "DiffAbsCI"] = (f"{lo_:.1f}--{hi_:.1f}" if d[1] * d[2] > 0 else f"{100 * d[1]:+.1f} to {100 * d[2]:+.1f}")
            M[nm + "DiffCI"] = f"{100 * d[1]:+.1f} to {100 * d[2]:+.1f}"
            vd = e["viol_diff"]
            M[nm + "ViolDiff"] = f"{100 * vd[0]:+.1f}"
            M[nm + "ViolDiffCI"] = f"{100 * vd[1]:+.1f} to {100 * vd[2]:+.1f}"
            M[nm + "P"] = _p(e["p_holm"])
            M[nm + "Wins"] = str(e["wins"])
    DPW = {"Oracle (Pauli model)": "Orc", "Oracle + margin 0.005": "OrcM", "ACED": "Aced", "ACED + margin 0.005": "AcedM",
           "ACED robust (abstention + LCB z=1)": "Rob", "ACED robust, device-aware": "Robj",
           "Tomography 10% + heralds": "TomoH", "DEJMPS R=3": "DejThree"}
    for key, e in (g("damping_ext") or {}).items():
        gam, pol = key.split("|")
        nm = "DampX" + {"0.01": "One", "0.03": "Three"}[gam] + DPW[pol]
        M[nm + "Ratio"] = f"{e['ratio'][0]:.2f}"
        M[nm + "Viol"] = _pct(e["viol"][0], 1)
        M[nm + "ViolCI"] = f"{100 * e['viol'][1]:.1f}--{100 * e['viol'][2]:.1f}\\%"
        M["DampXRuns"] = str(e["n"])
    for key, e in (g("robust") or {}).items():
        pert, pol = key.split("|")
        if pert not in ROB_WORD or pol not in ROB_PWORD:
            continue
        nm = "Rob" + ROB_WORD[pert] + ROB_PWORD[pol]
        M[nm + "Ratio"] = f"{e['ratio'][0]:.2f}"
        M[nm + "Viol"] = _pct(e["viol"][0], 1)
        M[nm + "ViolCI"] = f"{100 * e['viol'][1]:.1f}--{100 * e['viol'][2]:.1f}\\%"
        M[nm + "Abst"] = _pct(e["abstain"])
    for k, v in (g("seq_sweep_macros") or {}).items():
        M[k] = v
    for k, v in (g("hw_macros") or {}).items():
        M[k] = v
    M.setdefault("HwAbstract", "")
    for k in ("BudgetText", "SensText"):
        M.setdefault(k, r"\todo{%s: results pending}" % k)
    # budget
    sl = g("budget_slopes") or {}
    for sc, nm in (("fast_drift", "Fast"), ("slow_drift", "Slow"), ("diurnal", "Diurnal")):
        M[f"BudgetSlope{nm}"] = f"{-sl[sc]:.2f}" if sc in sl else r"\todo{n/a}"
    gaps = [g(f"budget_esterr_{sc}_256") / g(f"budget_bound_{sc}_256") for sc in ("fast_drift", "slow_drift", "diurnal")
            if g(f"budget_esterr_{sc}_256") and g(f"budget_bound_{sc}_256")]
    if gaps:
        M["BudgetGapMin"] = f"{min(gaps):.0f}"
        M["BudgetGapMax"] = f"{max(gaps):.0f}"
    if sl:
        M["BudgetSlopeMin"] = f"{min(-v for v in sl.values()):.2f}"
        M["BudgetSlopeMax"] = f"{max(-v for v in sl.values()):.2f}"
    NW = {32: "ThirtyTwo", 64: "SixtyFour", 256: "TwoFiftySix", 1024: "OneK", 4096: "FourK"}
    for N in (32, 64, 256, 1024, 4096):
        for p, nm in (("ACED", "Aced"), ("Tomography 10%", "Tomo")):
            v = g(f"budget_{p}_{N}")
            M[f"Budget{nm}N{NW[N]}"] = _pct(v[0]) if v else r"\todo{n/a}"
    # FT
    fl = g("ft_logical_min_d") or {}
    M["FtKappa"] = f"{(g('ft_kappa_anisotropic') or {}).get('adaptive', float('nan')):.2f}"
    M["FtKappaDej"] = f"{(g('ft_kappa_anisotropic') or {}).get('dejmps', float('nan')):.2f}"
    a9 = g("ft_aniso_d9") or {}
    M["FtAnisoDnineAdaptive"] = f"{a9.get('adaptive', [float('nan')])[0]:.1f}"
    M["FtAnisoDnineDejmps"] = f"{a9.get('dejmps', [float('nan')])[0]:.1f}"
    M["FtBbpsswFloor"] = _sci(g("ft_bbpssw_floor_d27"), 1)
    # placeholders so the draft compiles while experiments are still running
    for tab, ncol in (("table_sens.tex", 4), ("table_physics.tex", 3), ("table_ft.tex", 7), ("table_main.tex", 7)):
        f = ROOT / "paper" / tab
        if not f.exists():
            f.write_text(r"\todo{pending}" + " &" * (ncol - 1) + r" \\" + "\n")
    for fig in ("fig_budget.pdf", "fig_seq.pdf", "fig_hw.pdf"):
        f = FIG / fig
        if not f.exists():
            fg, ax = plt.subplots(figsize=(COL1, 1.2))
            ax.text(0.5, 0.5, "pending", ha="center", va="center", color="red")
            ax.axis("off")
            fg.savefig(f)
            plt.close(fg)
    bad = [k for k in M if not k.isalpha()]
    assert not bad, f"macro names must be letters only: {bad}"
    out = ["% generated by scripts/make_paper_figures.py -- do not edit"]
    for k, v in sorted(M.items()):
        v = re.sub(r"(?<![\w{^$\\-])-(?=\d)", r"\\ensuremath{-}", str(v))
        out.append(f"\\newcommand{{\\nm{k}}}{{{v}}}")
    (ROOT / "paper" / "numbers.tex").write_text("\n".join(out) + "\n")
    print(f"numbers.tex: {len(M)} macros")


# ---------------------------------------------------------------------------
# Hardware (IBM) -- uses a real-backend analysis if present, else the emulator dry run
# ---------------------------------------------------------------------------
def fig_hw():
    files = sorted(RES.glob("ibm_hw_*_analysis.json"))
    real = [f for f in files if "fake" not in f.name]
    if not files:
        print("hw: no analysis")
        return
    f = (real or files)[-1]
    d = json.loads(f.read_text())
    emu = not real
    fs = d.get("fidelity_summary", {})
    ucol = {"Z": "#2471a3", "X": "#c0392b", "Y": "#1e8449"}
    fig, axs = plt.subplots(1, 4, figsize=(COL2, 1.75), gridspec_kw={"wspace": 0.55})
    # (a) pattern-level homogeneity
    ax = axs[0]
    for pt in d["patterns"]:
        fr = pt["frame"]
        for key, col, off in (("even", "#555555", -0.18), ("odd", "#e67e22", 0.18)):
            v = 1e3 * (np.array(list(pt[key]["patterns"].values())) - pt[key]["p_pooled"])
            ax.plot(np.full(len(v), fr + off) + np.linspace(-0.1, 0.1, len(v)), v, ".", ms=2.2, color=col,
                    label=(r"equal $x$ bits" if key == "even" else r"different $x$ bits") if fr == 0 else None)
    ax.axhline(0, color="k", lw=0.5)
    pbar = (1 - np.mean(d["beta_frames"])) / 2
    se = 1e3 * np.sqrt(pbar * (1 - pbar) / d["shots"])
    ax.axhspan(-2 * se, 2 * se, color="#dddddd", lw=0, zorder=0)
    ax.set_ylim(-16, 16)
    ax.legend(fontsize=5, loc="upper right", handletextpad=0.1)
    ax.set_xticks(range(6))
    ax.set_xticklabels([f"{i}\n{pt['undetected']}" for i, pt in enumerate(d["patterns"])], fontsize=6)
    ax.set_xlabel("frame / undetected error")
    ax.set_ylabel(r"$p_{ab}-\bar p$ ($10^{-3}$)")
    panel(ax, "(a)")
    # (b) residuals from a single-beta herald curve, per frame (binned in x_u); shot-noise band
    ax = axs[1]
    bcom = d["beta_model"]
    edges = np.linspace(0.78, 0.98, 9)
    for fr in range(6):
        u = d["patterns"][fr]["undetected"]
        c = [r for r in d["collapse"] if r["frame"] == fr]
        x = np.array([r["x_u"] for r in c])
        res = np.array([r["measured"] for r in c]) - 0.5 * (1 + bcom * (2 * x - 1) ** 2)
        idx = np.digitize(x, edges)
        xm = [x[idx == k].mean() for k in range(1, len(edges)) if (idx == k).sum() >= 3]
        rm = [res[idx == k].mean() for k in range(1, len(edges)) if (idx == k).sum() >= 3]
        ax.plot(xm, 1e3 * np.array(rm), "-o", ms=2, lw=0.7, color=ucol[u], label=f"u={u}" if fr in (0, 1, 2) else None)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel(r"$x_u$")
    ax.set_ylabel(r"residual, common $\beta$ ($10^{-3}$)")
    ax.legend(fontsize=5, loc="lower left", handlelength=1.2)
    panel(ax, "(b)")
    # (c) frame-dependent parity bias
    ax = axs[2]
    bse = fs.get("beta_boot_se") or [pt["beta_se"] for pt in d["patterns"]]
    for fr, pt in enumerate(d["patterns"]):
        ax.errorbar(fr, d["beta_frames"][fr], yerr=2 * bse[fr], fmt="o", ms=3, color=ucol[pt["undetected"]],
                    capsize=0, lw=0.8)
    ax.axhline(d["beta_model"], color="k", lw=0.6, ls="--")
    ax.set_xticks(range(6))
    ax.set_xticklabels([f"{i}\n{pt['undetected']}" for i, pt in enumerate(d["patterns"])], fontsize=6)
    ax.set_xlabel("frame / undetected error")
    ax.set_ylabel(r"parity bias $\beta_f$")
    panel(ax, "(c)")
    # (d) delivered fidelity vs herald-fitted model
    ax = axs[3]
    for r in d["fidelity"]:
        u = d["patterns"][r["frame"]]["undetected"]
        ax.plot(r["F_model"], r["F_meas_corrected"], "o", ms=2.5, mfc="none", mew=0.7, color=ucol[u])
    lo = min(min(r["F_model"], r["F_meas_corrected"]) for r in d["fidelity"]) - 0.01
    hi = max(max(r["F_model"], r["F_meas_corrected"]) for r in d["fidelity"]) + 0.01
    ax.plot([lo, hi], [lo, hi], "k:", lw=0.6)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(r"model $F'$")
    ax.set_ylabel(r"measured $F'$")
    panel(ax, "(d)")
    fig.savefig(FIG / "fig_hw.pdf")
    plt.close(fig)

    b = np.array(d["beta_frames"])
    est = d["estimation"]
    name = d["backend"].replace("_", r"\_")
    med = lambda n, k: float(np.median([x[k] for x in est if x["n_per_frame"] == n]))
    cal = d.get("calibration") or json.loads(Path(d["source"]).read_text()).get("calibration", {})
    raw = json.loads((ROOT / d["source"]).read_text()) if (ROOT / d["source"]).exists() else {}
    cal = raw.get("calibration", {})
    cz = [v for v in cal.get("edges", {}).values() if v is not None]
    ro = [v for v in cal.get("readout", {}).values() if v is not None]
    pz = fs.get("beta_partner_z", {})
    pd_ = fs.get("partner_mean", {})
    pse = fs.get("partner_se", {})
    M = {"HwBackend": (r"\texttt{%s}" % name), "HwEmulated": "emulated" if emu else "hardware",
         "HwShots": str(d["shots"]), "HwTwoQ": f"{d['mean_2q_gates']:.0f}", "HwJobId": r"\texttt{%s}" % d["job_id"],
         "HwCzErr": f"{np.median(cz):.4f}" if cz else "--", "HwReadoutErr": f"{np.median(ro):.4f}" if ro else "--",
         "HwBetaMin": f"{b.min():.3f}", "HwBetaMax": f"{b.max():.3f}", "HwBetaModel": f"{d['beta_model']:.3f}",
         "HwBetaSE": f"{np.mean(fs.get('beta_boot_se', [np.nan])):.3f}",
         "HwBetaChi": f"{fs.get('beta_equal_chi2', float('nan')):.0f}",
         "HwBetaP": _sci(fs.get("beta_equal_p"), 0) if fs.get("beta_equal_p") else "--",
         "HwBetaZ": f"{fs.get('beta_by_u', {}).get('Z', float('nan')):.3f}",
         "HwBetaX": f"{fs.get('beta_by_u', {}).get('X', float('nan')):.3f}",
         "HwBetaY": f"{fs.get('beta_by_u', {}).get('Y', float('nan')):.3f}",
         "HwBetaPartnerZmax": f"{max(abs(v) for v in pz.values()):.1f}" if pz else "--",
         "HwPatternMaxDev": f"{d['pattern_maxdev']:.3f}", "HwPatternMinP": f"{d['pattern_min_pvalue']:.3f}",
         "HwCollapseRms": f"{d['collapse_rms']:.4f}", "HwCollapseZ": f"{d['collapse_z_rms']:.2f}",
         "HwPropTwoZ": f"{d['prop2_z_rms']:.2f}", "HwPropTwoDpMax": f"{d['prop2_absdp_max']:.4f}",
         "HwTdFiveHundred": f"{med(500, 'td_pf'):.3f}", "HwTdTwoThousand": f"{med(2000, 'td_pf'):.3f}",
         "HwTdInvFiveHundred": f"{med(500, 'td_inversion'):.3f}", "HwTdInvTwoThousand": f"{med(2000, 'td_inversion'):.3f}",
         "HwEffPtwo": f"{d['effective_noise']['p2']:.3f}", "HwEffPm": f"{d['effective_noise']['pm']:.3f}",
         "HwRmseFitted": f"{d['rmse_test_fitted']:.4f}", "HwRmseIdeal": f"{d['rmse_test_ideal']:.3f}",
         "HwZTest": f"{d['z_test_rms']:.2f}",
         "HwFidOffset": f"{-100 * fs.get('mean_diff', float('nan')):.1f}",
         "HwFidOffsetSE": f"{100 * fs.get('mean_diff_se', float('nan')):.1f}",
         "HwPartnerMin": f"{100 * min(abs(v) for v in pd_.values()):.1f}" if pd_ else "--",
         "HwPartnerMax": f"{100 * max(abs(v) for v in pd_.values()):.1f}" if pd_ else "--",
         "HwPartnerSigMin": f"{min(abs(pd_[k]) / pse[k] for k in pd_):.1f}" if pd_ else "--",
         "HwPartnerSigMax": f"{max(abs(pd_[k]) / pse[k] for k in pd_):.1f}" if pd_ else "--"}
    if emu:
        M["HwAbstract"] = (r"is prepared; on the device's noise model the herald curve holds to within shot noise "
                           r"\todo{replace with the result of the IBM run}")
    save_numbers({"hw_macros": M, "hw_source": f.name, "hw_emulated": emu})
    print("hw", f.name, {k: v for k, v in M.items()})


# ---------------------------------------------------------------------------
# SeQUeNCe: open-loop validation, closed-loop validation, (T2, L) sweep
# ---------------------------------------------------------------------------
SEQ_POLS = ["Omniscient until-target (DEJMPS)", "Oracle (raw state known)", "ACED", "ACED self-calibrating",
            "ACED self-calibrating, floor", "ACED robust, device-aware", "ACED robust, device-aware, floor",
            "ACED self-calibrating, one-epoch delay", "ACED self-calibrating, coverage 1/5",
            "ACED without storage model", "ACED wrong gate-noise structure",
            "Tomography 10%", "Tomography 10% + heralds", "DEJMPS R=2", "DEJMPS R=3"]
SWEEP_PLOT = ["Omniscient until-target (DEJMPS)", "Oracle (raw state known)", "ACED", "ACED self-calibrating",
              "ACED self-calibrating, coverage 1/5", "ACED robust, device-aware", "Tomography 10%", "DEJMPS R=3"]
SEQ_TEX = {"Omniscient until-target (DEJMPS)": "Omniscient, DEJMPS until target",
           "Oracle (raw state known)": "Oracle (raw state known)", "ACED": r"\ACED{}",
           "ACED self-calibrating": r"\ACED{}, device-aware", "ACED without storage model": r"\ACED{}, no storage model",
           "ACED robust, device-aware": r"\ACED{} robust, device-aware", "Tomography 10% + heralds": r"Tomography 10\% + heralds",
           "ACED wrong gate-noise structure": r"\ACED{}, wrong gate-noise model", "Tomography 10%": r"Tomography 10\%",
           "DEJMPS R=2": "DEJMPS, $R=2$", "DEJMPS R=3": "DEJMPS, $R=3$",
           "ACED self-calibrating, floor": r"\ACED{}, device-aware, prior $\ge1$",
           "ACED robust, device-aware, floor": r"\ACED{} robust, device-aware, prior $\ge1$",
           "ACED self-calibrating, one-epoch delay": r"\ACED{}, device-aware, plan delayed one epoch",
           "ACED self-calibrating, coverage 1/5": r"\ACED{}, device-aware, frame coverage 1 in 5"}
SEQ_C = {"ACED self-calibrating, floor": "#b9770e", "ACED self-calibrating, coverage 1/5": "#b9770e", "Omniscient until-target (DEJMPS)": "#8e44ad", "Oracle (raw state known)": "#222222", "ACED": C["ACED"],
         "ACED self-calibrating": C["ACED (device-aware)"], "Tomography 10%": C["Tomography 10%"],
         "ACED robust, device-aware": "#1e8449",
         "DEJMPS R=3": "#95a5a6"}


def fig_seq():
    ol = load("seq_openloop.json")
    cl = load("seq_closedloop_v2.json") or load("seq_closedloop.json")
    sw = load("seq_paper_v2.json") or load("seq_paper.json")
    upd = {}
    # closed-loop validation table (5 km, 100 epochs)
    if cl:
        lines = []
        for p in SEQ_POLS:
            cells = []
            for reg in ("benign", "ageing"):
                rr = [r for r in cl if r["policy"] == p and r["regime"] == reg]
                g = boot_ci([r["goodput"] for r in rr], seed=5)
                v = float(np.sum([r["delivered"] - r["good"] for r in rr]) / max(1, np.sum([r["delivered"] for r in rr])))
                rate = float(np.mean([r["good_per_epoch"] for r in rr]) / 0.01)
                cells.append(f"{rate:.0f} & {100 * v:.1f} & {len(rr)}")
                rng = np.random.default_rng(11)
                bs = []
                for _ in range(4000):
                    idx = rng.integers(0, len(rr), len(rr))
                    dd = sum(rr[i]["delivered"] for i in idx)
                    bs.append(sum(rr[i]["delivered"] - rr[i]["good"] for i in idx) / max(dd, 1))
                upd[f"seqcl|{reg}|{p}"] = {"goodput": g, "viol": v, "rate_hz": rate, "n": len(rr),
                                           "viol_ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                           "viol_max_run": float(max((r["delivered"] - r["good"]) / max(r["delivered"], 1) for r in rr))}
            if all(c.endswith("& 0") for c in cells):
                continue
            lines.append(f"{SEQ_TEX[p]} & " + " & ".join(cells) + r" \\")
        (ROOT / "paper" / "table_seq.tex").write_text("\n".join(lines) + "\n")
        # paired gains over tomography on common runs
        for reg in ("benign", "ageing"):
            for p, nm, base in (("ACED self-calibrating", "acedj", "Tomography 10%"),
                                ("ACED robust, device-aware", "robj", "Tomography 10%"), ("ACED", "aced", "Tomography 10%"),
                                ("ACED self-calibrating", "acedjvsh", "Tomography 10% + heralds"),
                                ("ACED self-calibrating, floor", "floor", "Tomography 10%"),
                                ("ACED self-calibrating, floor", "floorvsh", "Tomography 10% + heralds"),
                                ("ACED self-calibrating, one-epoch delay", "delay", "Tomography 10%"),
                                ("ACED self-calibrating, one-epoch delay", "delayvsj", "ACED self-calibrating"),
                                ("ACED self-calibrating, coverage 1/5", "cov", "Tomography 10%"),
                                ("ACED self-calibrating, coverage 1/5", "covvsj", "ACED self-calibrating")):
                A_ = {(r["scenario"], r["seed"]): r["good_per_epoch"] for r in cl if r["policy"] == p and r["regime"] == reg}
                T_ = {(r["scenario"], r["seed"]): r["good_per_epoch"] for r in cl
                      if r["policy"] == base and r["regime"] == reg}
                ks = [k for k in A_ if k in T_ and T_[k] > 0]
                if not ks:
                    continue
                gains = [A_[k] / T_[k] - 1 for k in ks]
                gci = boot_ci(gains, seed=12)
                wins = int(sum(x > 0 for x in gains))
                from scipy.stats import binomtest
                upd[f"seqgain|{reg}|{nm}"] = {"gain": gci, "wins": wins, "n": len(ks),
                                               "sign_p": float(binomtest(wins, len(ks)).pvalue)}
    fig = plt.figure(figsize=(COL2, 1.9))
    gs = fig.add_gridspec(1, 4, wspace=0.6, width_ratios=[1.25, 1, 1, 1])
    ax = fig.add_subplot(gs[0])
    if ol:
        for i, r in enumerate(ol):
            x = i
            ax.plot(x, r["F_meas"], "o", ms=3.5, color="k", zorder=3, label="SeQUeNCe" if i == 0 else None)
            ax.plot(x, r["F_model_noage"], "s", ms=4, mfc="none", color="#2471a3", label="model, no storage" if i == 0 else None)
            ax.plot(x, r["F_model_storage"], "x", ms=4, color=C["ACED"], label="model, storage times" if i == 0 else None)
        ax.axvline(3.5, color="k", lw=0.4, ls=":")
        ax.set_xticks(range(len(ol)))
        ax.set_xticklabels(["".join(n[-1] for n in r["frame_names"]) for r in ol], fontsize=5.5)
        ax.text(1.5, 0.975, "no ageing", ha="center", fontsize=6)
        ax.text(5.5, 0.975, r"$T_2=20$ ms", ha="center", fontsize=6)
        ax.set_ylim(0.895, 0.98)
        ax.set_xlabel("undetected error, round 1\u20132(\u20133)", fontsize=6.5)
        ax.set_ylabel(r"delivered $F$")
        ax.legend(fontsize=5, loc="lower left")
        upd["seq_ol_maxdev_noage"] = float(max(abs(r["F_meas"] - r["F_model_noage"]) for r in ol if r["T2"] > 10))
        upd["seq_ol_maxdev_storage"] = float(max(abs(r["F_meas"] - r["F_model_storage"]) for r in ol if r["T2"] < 10))
        upd["seq_ol_maxdev_nostorage_ageing"] = float(max(abs(r["F_meas"] - r["F_model_noage"]) for r in ol if r["T2"] < 10))
    panel(ax, "(a)")
    if sw:
        T2s = sorted({r["T2"] for r in sw})
        Ls = sorted({r["L"] for r in sw})
        pols = [p for p in SEQ_POLS if any(r["policy"] == p for r in sw)]
        for k, T2 in enumerate(T2s):
            ax = fig.add_subplot(gs[k + 1])
            for p in pols:
                ys, vs, xs = [], [], []
                for L in Ls:
                    rr = [r for r in sw if r["policy"] == p and r["T2"] == T2 and r["L"] == L]
                    if not rr:
                        continue
                    xs.append(L / 1e3)
                    ys.append(np.mean([r["good_per_epoch"] for r in rr]) / 0.01)
                    vs.append(np.sum([r["delivered"] - r["good"] for r in rr]) / max(1, np.sum([r["delivered"] for r in rr])))
                    upd[f"seqsw|{T2}|{L}|{p}"] = {"rate_hz": float(ys[-1]), "viol": float(vs[-1]), "n": len(rr),
                                                  "raw_per_epoch": float(np.mean([r["raw_per_epoch"] for r in rr]))}
                if not xs or p not in SWEEP_PLOT:
                    continue
                col = SEQ_C.get(p, "#999999")
                ax.plot(xs, np.maximum(ys, 1e-1), "--" if p.startswith("Omni") else "-", color=col, lw=0.8,
                        label=p if k == 0 else None)
                for x, y, v in zip(xs, ys, vs):
                    ax.plot(x, max(y, 1e-1), "o", ms=3, color=col, mfc=col if v <= 0.1 else "white", mew=0.8)
            ax.set_yscale("log")
            ax.set_ylim(0.05, 1.2e4)
            ax.set_xticks([2, 5, 10])
            ax.set_xticks([], minor=True)
            ax.set_xlim(1, 11)
            ax.set_xlabel(r"$L$ (km)")
            if k == 0:
                ax.set_ylabel(r"pairs $\geq F^\star$ per s")
            ax.set_title(rf"$T_2={T2 * 1e3:.0f}$ ms", fontsize=7)
            panel(ax, "(" + "bcd"[k] + ")")
        h, l = fig.axes[1].get_legend_handles_labels()
        l = [x.replace("Omniscient until-target (DEJMPS)", "omniscient (DEJMPS to target)")
             .replace("Oracle (raw state known)", "oracle").replace("ACED self-calibrating", "ACED, device-aware")
             for x in l]
        fig.legend(h, l, loc="upper center", ncol=4, fontsize=5.5, bbox_to_anchor=(0.62, 1.2))
    fig.savefig(FIG / "fig_seq.pdf")
    plt.close(fig)
    sm = {}
    if sw:
        cell = lambda T2, L, p: upd.get(f"seqsw|{T2}|{L}|{p}")
        cells = sorted({(r["T2"], r["L"]) for r in sw})
        feas = [c for c in cells if (cell(*c, "Omniscient until-target (DEJMPS)") or {}).get("rate_hz", 0) > 1]
        infeas = [c for c in cells if c not in feas]
        gj = [cell(*c, "ACED self-calibrating")["rate_hz"] / cell(*c, "Tomography 10%")["rate_hz"] - 1 for c in feas]
        ga = [cell(*c, "ACED")["rate_hz"] / cell(*c, "Tomography 10%")["rate_hz"] - 1 for c in feas]
        vj = [cell(*c, "ACED self-calibrating")["viol"] for c in feas]
        va = [cell(*c, "ACED")["viol"] for c in feas]
        vo = [cell(*c, "Oracle (raw state known)")["viol"] for c in feas]
        vt = [cell(*c, "Tomography 10%")["viol"] for c in feas]
        runs = [r for r in sw if r["policy"] == "ACED self-calibrating" and (r["T2"], r["L"]) in feas]
        worst = max(runs, key=lambda r: (r["delivered"] - r["good"]) / max(r["delivered"], 1))
        sm = {"SeqSweepCells": str(len(cells)), "SeqSweepFeasible": str(len(feas)),
              "SeqSweepSeeds": str(len({r["seed"] for r in sw})), "SeqSweepEpochs": "60",
              "SeqSweepGainMin": _pct(min(gj)), "SeqSweepGainMax": _pct(max(gj)),
              "SeqSweepAcedGainMin": _pct(min(ga)), "SeqSweepAcedGainMax": _pct(max(ga)),
              "SeqSweepAcedjBelow": str(sum(v <= 0.1 for v in vj)), "SeqSweepAcedBelow": str(sum(v <= 0.1 for v in va)),
              "SeqSweepOrcBelow": str(sum(v <= 0.1 for v in vo)), "SeqSweepTomoBelow": str(sum(v <= 0.1 for v in vt)),
              "SeqSweepOrcViolMax": _pct(max(vo), 1), "SeqSweepAcedViolMax": _pct(max(va), 1),
              "SeqSweepAcedjViolMax": _pct(max(vj), 1),
              "SeqSweepWorstRun": _pct((worst["delivered"] - worst["good"]) / max(worst["delivered"], 1)),
              "SeqSweepWorstTtwo": f"{worst['T2']:g}", "SeqSweepWorstL": f"{worst['L'] / 1e3:g}",
              "SeqSweepInfeasible": ", ".join(f"$T_2={c[0] * 1e3:.0f}$~ms, $L={c[1] / 1e3:.0f}$~km" for c in infeas),
              "SeqSweepRawTen": f"{np.mean([r['raw_per_epoch'] for r in sw if r['L'] == 10000.0]):.0f}",
              "SeqSweepRawTwo": f"{np.mean([r['raw_per_epoch'] for r in sw if r['L'] == 2000.0]):.0f}"}
        rob = "ACED robust, device-aware"
        if any(r["policy"] == rob for r in sw):
            inf_rows = lambda pol: [r for r in sw if r["policy"] == pol and (r["T2"], r["L"]) in infeas]
            sm["SeqSweepRobDelivInf"] = str(sum(r["delivered"] for r in inf_rows(rob)))
            sm["SeqSweepRobWithheldInf"] = str(sum(r.get("withheld", 0) for r in inf_rows(rob)))
            dl = [sum(r["delivered"] for r in inf_rows(p_)) for p_ in ("ACED", "ACED self-calibrating")]
            sm["SeqSweepAcedDelivInf"] = str(sum(r["delivered"] - r["good"] for r in inf_rows("ACED")))
            sm["SeqSweepAcedjDelivInf"] = str(sum(r["delivered"] - r["good"] for r in inf_rows("ACED self-calibrating")))
            vr = [cell(*c, rob)["viol"] for c in feas if cell(*c, rob)]
            sm["SeqSweepRobBelow"] = str(sum(v <= 0.1 for v in vr))
            rr_ = [r for r in sw if r["policy"] == rob and (r["T2"], r["L"]) in feas]
            wr = max(rr_, key=lambda r: (r["delivered"] - r["good"]) / max(r["delivered"], 1))
            sm["SeqSweepRobWorstRun"] = _pct((wr["delivered"] - wr["good"]) / max(wr["delivered"], 1))
            sm["SeqSweepRobWorstTtwo"] = f"{wr['T2']:g}"
            sm["SeqSweepRobWorstL"] = f"{wr['L'] / 1e3:g}"
            ga = [cell(*c, rob)["rate_hz"] / cell(*c, "Tomography 10%")["rate_hz"] - 1 for c in feas]
            sm["SeqSweepRobGainMin"] = _pct(min(ga))
            sm["SeqSweepRobGainMax"] = _pct(max(ga))
            ab = {c: np.mean([r.get("abstain_epochs", 0) for r in sw if r["policy"] == rob and (r["T2"], r["L"]) == c])
                  for c in feas}
            sm["SeqSweepRobAbstMax"] = _pct(max(ab.values()))
            cmax = max(ab, key=ab.get)
            sm["SeqSweepRobAbstMaxCell"] = f"$T_2={cmax[0] * 1e3:.0f}$~ms, $L={cmax[1] / 1e3:.0f}$~km"
        for pol_, nm_ in (("ACED self-calibrating, floor", "Floor"), ("ACED robust, device-aware, floor", "RobFloor"),
                          ("ACED self-calibrating, coverage 1/5", "Cov")):
            if any(r["policy"] == pol_ for r in sw):
                vr = [cell(*c, pol_)["viol"] for c in feas if cell(*c, pol_)]
                sm[f"SeqSweep{nm_}Below"] = str(sum(v <= 0.1 for v in vr))
                sm[f"SeqSweep{nm_}ViolMax"] = _pct(max(vr), 1)
                rr_ = [r for r in sw if r["policy"] == pol_ and (r["T2"], r["L"]) in feas]
                wr = max(rr_, key=lambda r: (r["delivered"] - r["good"]) / max(r["delivered"], 1))
                sm[f"SeqSweep{nm_}WorstRun"] = _pct((wr["delivered"] - wr["good"]) / max(wr["delivered"], 1))
                sm[f"SeqSweep{nm_}WorstCell"] = f"$T_2={wr['T2']:g}$~s, $L={wr['L'] / 1e3:g}$~km"
                gg = [cell(*c, pol_)["rate_hz"] / cell(*c, "Tomography 10%")["rate_hz"] - 1 for c in feas if cell(*c, pol_)]
                sm[f"SeqSweep{nm_}GainMin"] = _pct(min(gg))
                sm[f"SeqSweep{nm_}GainMax"] = _pct(max(gg))
        # the device-aware failure cell: runs of the unconstrained and the one-sided prior
        wc = (worst["T2"], worst["L"])
        for pol_, nm_ in (("ACED self-calibrating", "Acedj"), ("ACED self-calibrating, floor", "Floor"),
                          ("ACED self-calibrating, coverage 1/5", "Cov")):
            rr_ = [r for r in sw if r["policy"] == pol_ and (r["T2"], r["L"]) == wc]
            if rr_:
                sm[f"SeqSweepWorstCell{nm_}Runs"] = ", ".join(
                    _pct((r["delivered"] - r["good"]) / max(r["delivered"], 1)) for r in sorted(rr_, key=lambda r: r["seed"]))
        sm["SeqSweepVjMaxCellMean"] = _pct(max(vj), 1)
        # single runs of the device-aware variant above delta, per feasible cell
        rv = {c: sorted(((r["delivered"] - r["good"]) / max(r["delivered"], 1) for r in sw
                         if r["policy"] == "ACED self-calibrating" and (r["T2"], r["L"]) == c), reverse=True) for c in feas}
        sm["SeqSweepAcedjCellsRunAbove"] = str(sum(v[0] > 0.1 for v in rv.values()))
        sm["SeqSweepAcedjSecondWorstRun"] = _pct(sorted([x for v in rv.values() for x in v], reverse=True)[1])
        pr = [np.mean([r["good_per_epoch"] for r in sw if r["policy"] == "ACED self-calibrating, coverage 1/5"
                       and (r["T2"], r["L"]) == c]) < np.mean([r["good_per_epoch"] for r in sw
                       if r["policy"] == "ACED self-calibrating" and (r["T2"], r["L"]) == c]) for c in feas]
        sm["SeqSweepCovSlowerCells"] = str(int(sum(pr)))
        ca = feas[int(np.argmax(va))]
        sm["SeqSweepAcedWorstCell"] = f"$T_2={ca[0] * 1e3:.0f}$~ms, $L={ca[1] / 1e3:.0f}$~km"
        sm["SeqSweepAcedAboveCells"] = "; ".join(f"$T_2={c[0] * 1e3:.0f}$~ms, $L={c[1] / 1e3:.0f}$~km ({100 * v:.1f}\\%)"
                                                 for c, v in zip(feas, va) if v > 0.1)
        upd_s = {"seq_sweep_macros": sm}
        save_numbers(upd_s)
        print("sweep", sm)
    save_numbers({"seq": upd})
    print("seq", {k: v for k, v in upd.items() if not k.startswith("seqsw")})


def frames3():
    """Oracle goodput with all six frames vs each fixed three-frame set (one frame per undetected error)
    and vs the DEJMPS schedule, over the drifting-link states of the benchmark."""
    from itertools import product as iprod
    from aced.link import SCENARIOS
    from aced.planner import dejmps_actions, evaluate_actions, evaluate_actions_fast_full
    Q = np.concatenate([SCENARIOS[sc].generate(seed)[::4] for sc in DRIFT for seed in range(12)])
    def best(F, Y):
        G = Y * (F >= 0.95)
        return G.max(axis=1)
    F, Y = evaluate_actions_fast_full(Q, 3, NISQ)
    full = best(F, Y).mean()
    byu = defaultdict(list)
    for f in range(N_FRAMES):
        byu[undetected_error(f)].append(f)
    rel = []
    for choice in iprod(*[byu[u] for u in sorted(byu)]):
        F3, Y3 = evaluate_actions_fast_full(Q, 3, NISQ, frames=tuple(choice))
        rel.append(best(F3, Y3).mean() / full)
    Fd, Yd = evaluate_actions(Q, dejmps_actions(3), NISQ)
    dej = best(Fd, Yd).mean() / full
    save_numbers({"frames3_min": float(min(rel)), "frames3_max": float(max(rel)), "frames3_dejmps": float(dej),
                  "frames3_nstates": int(len(Q))})
    print("three-frame sets keep", min(rel), max(rel), "DEJMPS", dej, "states", len(Q))


# ---------------------------------------------------------------------------
# Revision: controller variants, robustness battery, damping extension
# ---------------------------------------------------------------------------
VARIANTS = ["ACED", "ACED + abstention", "ACED + LCB (z=1)", "ACED + LCB (z=1.645)", "ACED + LCB (z=1), M=512",
            "ACED robust (abstention + LCB z=1)", "ACED + frame coverage (1/20)", "ACED + frame coverage (1/5)",
            "ACED, first frame cycled", "ACED + periodic tomography", "Tomography 10% + heralds", "Tomography 10%",
            "ACED: one-epoch planning delay", "ACED: risk-neutral", "ACED: risk-neutral, M=512", "ACED: risk-neutral, R>=1",
            "ACED: Thompson sampling", "ACED: fixed drift step", "EKF + chance planner (step 0.05)"]
VAR_TEX = {"ACED: one-epoch planning delay": r"\ACED{}, one-epoch delay",
           "ACED: risk-neutral": r"\ACED{}, risk-neutral", "ACED: risk-neutral, M=512": r"\ACED{}, risk-neutral, $S=512$",
           "ACED: risk-neutral, R>=1": r"\ACED{}, risk-neutral, $R\ge1$",
           "ACED: Thompson sampling": r"Thompson sampling",
           "ACED: fixed drift step": r"\ACED{}, fixed step 0.05",
           "EKF + chance planner (step 0.05)": r"EKF, fixed step 0.05","ACED": r"\ACED{}", "ACED + abstention": r"\ACED{} + abstention",
           "ACED + LCB (z=1)": r"\ACED{} + lower bound, $z=1$", "ACED + LCB (z=1.645)": r"\ACED{} + lower bound, $z=1.645$",
           "ACED + LCB (z=1), M=512": r"\ACED{} + lower bound, $z=1$, $S=512$",
           "ACED robust (abstention + LCB z=1)": r"\ACED{} robust (abstention + bound $z=1$)",
           "ACED + frame coverage (1/20)": r"\ACED{} + frame coverage, 1 in 20", "ACED + frame coverage (1/5)": r"\ACED{} + frame coverage, 1 in 5",
           "ACED, first frame cycled": r"\ACED{}, first frame cycled", "ACED + periodic tomography": r"\ACED{} + periodic tomography",
           "Tomography 10% + heralds": r"Tomography 10\% + heralds", "Tomography 10%": r"Tomography 10\%"}


def table_variants():
    rows = load("paper_main.json")
    if not rows:
        return
    rat = ratios(rows)
    viol = defaultdict(dict)
    extra = defaultdict(dict)
    for r in rows:
        if r["scenario"] in DRIFT:
            k = (r["scenario"], r["seed"], r["N"])
            viol[r["policy"]][k] = r["violation"]
            extra[r["policy"]][k] = r
    base = rat["ACED"]
    T = {}
    for p in VARIANTS:
        if p not in rat:
            continue
        keys = sorted(rat[p])
        e = {"ratio": boot_ci([rat[p][k] for k in keys], seed=1), "viol": boot_ci([viol[p][k] for k in keys], seed=2),
             "abstain": (float(np.mean([extra[p][k]["abstain"] for k in keys]))
                         if all("abstain" in extra[p][k] for k in keys) else None),
             "overhead": float(np.mean([extra[p][k]["overhead"] for k in keys])),
             "violmax": float(max(viol[p].values())), "n": len(keys)}
        xm = [extra[p][k].get("xerr_measured") for k in keys]
        xu = [extra[p][k].get("xerr_unmeasured") for k in keys]
        if all(v is not None for v in xm + xu):
            e["xerr_meas"], e["xerr_unmeas"] = float(np.mean(xm)), float(np.mean(xu))
            e["est_err"] = float(np.mean([extra[p][k]["est_err"] for k in keys]))
        if p != "ACED":
            d = np.array([rat[p][k] - base[k] for k in keys if k in base])
            e["diff"] = boot_ci(d, seed=4)
            e["p_raw"] = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
            e["wins"] = int((d > 0).sum())
            dv = np.array([viol[p][k] - viol["ACED"][k] for k in keys if k in viol["ACED"]])
            e["viol_diff"] = boot_ci(dv, seed=5)
            e["viol_p_raw"] = float(stats.wilcoxon(dv).pvalue) if np.any(dv != 0) else 1.0
        T[p] = e
    order = sorted([p for p in T if "p_raw" in T[p]], key=lambda p: T[p]["p_raw"])
    run = 0.0
    for k, p in enumerate(order):
        run = max(run, min(1.0, (len(order) - k) * T[p]["p_raw"]))
        T[p]["p_holm"] = run
    lines = []
    for p in VARIANTS:
        if p not in T:
            continue
        e = T[p]
        xe = (f"{1e3 * e['xerr_meas']:.1f} / {1e3 * e['xerr_unmeas']:.1f}" if "xerr_meas" in e else "--")
        pv = "--" if p == "ACED" else f"{_p(e['p_holm'])} ({e['wins']})"
        sac = f"{100 * e['overhead']:.1f}" if e["overhead"] > 0 else "0"
        lines.append(f"{VAR_TEX[p]} & {sac} & {e['ratio'][0]:.2f} [{e['ratio'][1]:.2f}, {e['ratio'][2]:.2f}] & "
                     f"{100 * e['viol'][0]:.1f} [{100 * e['viol'][1]:.1f}, {100 * e['viol'][2]:.1f}] & "
                     f"{'--' if e['abstain'] is None else f'{100 * e[chr(97)+chr(98)+chr(115)+chr(116)+chr(97)+chr(105)+chr(110)]:.1f}'} & {xe} & {pv} \\\\")
        if p in ("ACED", "ACED robust (abstention + LCB z=1)", "ACED, first frame cycled", "Tomography 10%",
                 "ACED: one-epoch planning delay"):
            lines.append(r"\addlinespace[2pt]")
    (ROOT / "paper" / "table_variants.tex").write_text("\n".join(lines) + "\n")
    (RES / "paper_variants_stats.json").write_text(json.dumps(T, indent=1))
    save_numbers({"variants": T})
    for p, e in T.items():
        print(f"{p:40s} {e['ratio'][0]:.3f} viol {100*e['viol'][0]:.1f} abst {e['abstain']} "
              f"x {e.get('xerr_meas')} {e.get('xerr_unmeas')} p {e.get('p_holm')} wins {e.get('wins')}")


ROB_POLS = ["Oracle", "ACED", "ACED (device-aware)", "ACED robust (abstention + LCB z=1)", "ACED robust, device-aware",
            "Tomography 10% + heralds", "DEJMPS R=3"]
ROB_PERT = [("device_x0.5", r"device errors $\times0.5$"), ("device_x1.25", r"device errors $\times1.25$"),
            ("device_x1.5", r"device errors $\times1.5$"), ("device_x2", r"device errors $\times2$"),
            ("hardware_like", "hardware-like device"), ("hardware_frames", "hardware (frames) device"),
            ("pair_corr_0.02", "correlated pairs, $c=0.02$"),
            ("pair_corr", "correlated pairs, $c=0.1$"), ("fast_drift_x2", r"drift $\times2$"),
            ("frequent_jumps", "jumps every 15 epochs"), ("heavy_tail", "heavy-tailed drift")]
ROB_WORD = {"device_x0.5": "DevHalf", "device_x1.25": "DevOneQ", "device_x1.5": "DevOneH", "device_x2": "DevTwo",
            "hardware_like": "Hw", "hardware_frames": "HwFr", "pair_corr_0.02": "CorrLow", "pair_corr": "Corr", "fast_drift_x2": "Fast",
            "frequent_jumps": "Jumps", "heavy_tail": "Heavy"}
ROB_PWORD = {"Oracle": "OrcNom", "ACED": "Aced", "ACED (device-aware)": "Acedj",
             "ACED robust (abstention + LCB z=1)": "Rob", "ACED robust, device-aware": "Robj",
             "Tomography 10% + heralds": "TomoH", "DEJMPS R=3": "DejThree", "ACED + margin 0.015": "AcedMarg",
             "ACED robust, device-aware + margin 0.015": "RobjMarg", "Oracle (true model)": "OrcTrue"}


def table_robust():
    rows = load("robustness.json")
    if not rows:
        print("robust: no data")
        return
    ref = {(r["perturbation"], r["family"], r["seed"]): r["goodput"] for r in rows if r["policy"] == "Oracle (true model)"}
    out, lines = {}, []
    for pert, label in ROB_PERT:
        tr = [r for r in rows if r["perturbation"] == pert and r["policy"] == "Oracle (true model)"]
        cells = [f"{100 * np.mean([r['goodput'] for r in tr]):.1f} / {100 * np.mean([r['violation'] for r in tr]):.1f}"
                 if tr else "--"]
        for p in ROB_POLS:
            rr = [r for r in rows if r["perturbation"] == pert and r["policy"] == p
                  and ref.get((pert, r["family"], r["seed"]), 0) > 0]
            if not rr:
                cells.append("--")
                continue
            g = boot_ci([r["goodput"] / ref[(pert, r["family"], r["seed"])] for r in rr], seed=6)
            v = boot_ci([r["violation"] for r in rr], seed=7)
            ab = float(np.mean([r["goodput"] for r in rr]))
            out[f"{pert}|{p}"] = {"ratio": g, "viol": v, "n": len(rr), "abs": ab,
                                  "violmax": float(max(r["violation"] for r in rr)),
                                  "abstain": float(np.mean([r["abstain"] for r in rr]))}
            vtxt = f"{100 * v[0]:.1f}"
            if v[0] > 0.1:
                vtxt = r"\textbf{" + vtxt + "}"
            ab_ = out[f"{pert}|{p}"]["abstain"]
            if ab_ >= 0.05 and all("viol_deliv" in r for r in rr):
                vtxt += f" [{100 * pooled_vd(rr):.0f}]"
            cells.append(f"{100 * ab:.1f} / {vtxt}")
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    (ROOT / "paper" / "table_robust.tex").write_text("\n".join(lines) + "\n")
    for pert, _ in ROB_PERT:
        for p in ("ACED + margin 0.015", "ACED robust, device-aware + margin 0.015", "Oracle (true model)"):
            rr = [r for r in rows if r["perturbation"] == pert and r["policy"] == p
                  and ref.get((pert, r["family"], r["seed"]), 0) > 0]
            if rr:
                out[f"{pert}|{p}"] = {"ratio": boot_ci([r["goodput"] / ref[(pert, r["family"], r["seed"])] for r in rr], seed=6),
                                      "viol": boot_ci([r["violation"] for r in rr], seed=7), "n": len(rr),
                                      "violmax": float(max(r["violation"] for r in rr)),
                                      "abstain": float(np.mean([r["abstain"] for r in rr]))}
    save_numbers({"robust": out, "robust_units": {pert: len({(r['family'], r['seed']) for r in rows if r['perturbation'] == pert})
                                                 for pert, _ in ROB_PERT}})
    print("\n".join(lines))


def table_damping():
    rows = load("physics_damping_ext.json")
    if not rows:
        print("damping: no data")
        return
    ref = {(r["gamma"], r["scenario"], r["seed"]): r["goodput"] for r in rows if r["policy"] == "Oracle (Pauli model)"}
    names = ["Oracle (Pauli model)", "Oracle + margin 0.005", "ACED", "ACED + margin 0.005",
             "ACED robust (abstention + LCB z=1)", "ACED robust, device-aware", "Tomography 10% + heralds", "DEJMPS R=3"]
    tex = {"Oracle (Pauli model)": "Oracle (twirled model)", "Oracle + margin 0.005": "Oracle + margin 0.005",
           "ACED": r"\ACED{}", "ACED + margin 0.005": r"\ACED{} + margin 0.005",
           "ACED robust (abstention + LCB z=1)": r"\ACED{} robust", "ACED robust, device-aware": r"\ACED{} robust, device-aware",
           "Tomography 10% + heralds": r"Tomography 10\% + heralds", "DEJMPS R=3": "DEJMPS, $R=3$"}
    out, lines = {}, []
    for n in names:
        cells = []
        for gam in (0.01, 0.03):
            rr = [r for r in rows if r["policy"] == n and r["gamma"] == gam and ref.get((gam, r["scenario"], r["seed"]), 0) > 0]
            g = boot_ci([r["goodput"] / ref[(gam, r["scenario"], r["seed"])] for r in rr], seed=8)
            v = boot_ci([r["violation"] for r in rr], seed=9)
            ab = float(np.mean([r["goodput"] for r in rr]))
            out[f"{gam}|{n}"] = {"ratio": g, "viol": v, "n": len(rr), "abs": ab,
                                 "violmax": float(max(r["violation"] for r in rr))}
            vd = ""
            if all("viol_deliv" in r for r in rr) and np.mean([r.get("abstain", 0) for r in rr]) >= 0.05:
                vd = f" ({100 * pooled_vd(rr):.0f})"
            cells.append(f"{100 * ab:.1f} & {100 * v[0]:.1f} [{100 * v[1]:.1f}, {100 * v[2]:.1f}]{vd}")
        lines.append(f"{tex[n]} & " + " & ".join(cells) + r" \\")
    (ROOT / "paper" / "table_damping.tex").write_text("\n".join(lines) + "\n")
    save_numbers({"damping_ext": out})
    print("\n".join(lines))


FIGS = {"theory": fig_theory, "main": fig_main, "calib": fig_calib, "budget": fig_budget, "sens": table_sens, "physics": table_physics, "ft": table_ft, "hw": fig_hw, "variants": table_variants, "robust": table_robust, "damping": table_damping, "frames3": frames3, "seq": fig_seq, "tex": write_tex}


if __name__ == "__main__":
    which = sys.argv[1].split(",") if len(sys.argv) > 1 else list(FIGS)
    for w in which:
        FIGS[w]()
