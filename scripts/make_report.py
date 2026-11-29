"""Build figures and the self-contained HTML report (Portuguese)."""
from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RES = ROOT / "results"
FIG = ROOT / "figures"

# validated categorical slots (light mode) + neutral reference ink
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
COLORS = {"ACED": BLUE, "Tomography 10% (full)": ORANGE, "Distimation probes 10%": AQUA,
          "DEJMPS R=3": YELLOW, "DEJMPS R=2": MAGENTA, "Oracle (full)": INK2}
PT = {"ACED": "ACED", "ACED risk-neutral": "ACED (neutro a risco)",
      "ACED depth-only": "ACED (só profundidade)", "Oracle (full)": "Oráculo (completo)",
      "Oracle (DEJMPS depth)": "Oráculo (DEJMPS + profundidade)",
      "Static calibration": "Calibração estática", "DEJMPS R=2": "DEJMPS R=2 fixo",
      "DEJMPS R=3": "DEJMPS R=3 fixo", "BBPSSW R=3": "BBPSSW R=3 fixo",
      "Tomography 10% (full)": "Tomografia 10% (completo)",
      "Tomography 10% (DEJMPS depth)": "Tomografia 10% (DEJMPS + profundidade)",
      "Distimation probes 10%": "Distimação 10% (malha aberta)",
      "ACED self-calibrating": "ACED autocalibrante",
      "Tomography 10% (full) + device prior": "Tomografia 10% + prior do dispositivo"}
SCEN_PT = {"static": "estático", "slow_drift": "drift lento", "fast_drift": "drift rápido",
           "jumps": "saltos", "diurnal": "ciclo diurno"}
SCEN_TICK = {"static": "estático", "slow_drift": "drift\nlento", "fast_drift": "drift\nrápido",
             "jumps": "saltos", "diurnal": "ciclo\ndiurno"}
SCEN_ORDER = ["static", "slow_drift", "fast_drift", "jumps", "diurnal"]


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.title.set_color(INK)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=150, bbox_inches="tight", facecolor="#fcfcfb")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="#fcfcfb")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def load(name):
    p = RES / f"bench_{name}.json"
    return json.loads(p.read_text()) if p.exists() else []


def agg(rows, key, **filt):
    v = [r[key] for r in rows if all(r[k] == x for k, x in filt.items())]
    v = [x for x in v if x is not None]
    return (np.mean(v), np.std(v) / np.sqrt(max(len(v), 1)), len(v)) if v else (np.nan, np.nan, 0)


def _key(r):
    return (r["scenario"], r["seed"], r["N"], r["F_target"], r["p2_true"])


def ratio_to_oracle(rows, policy, **filt):
    """Mean of goodput(policy)/goodput(oracle) over matched runs (same scenario, seed, N,
    target and true device noise)."""
    sel = [r for r in rows if all(r[k] == x for k, x in filt.items())]
    orc = {_key(r): r["goodput"] for r in sel if r["policy"] == "Oracle (full)"}
    out = [r["goodput"] / orc[_key(r)] for r in sel
           if r["policy"] == policy and orc.get(_key(r), 0) > 0]
    return (np.mean(out), np.std(out) / np.sqrt(len(out)), len(out)) if out else (np.nan, np.nan, 0)


# ---------------------------------------------------------------------------
def fig_mechanism(main):
    rows = [r for r in main if r["scenario"] == "fast_drift" and r["seed"] == 0 and "series" in r]
    if not rows:
        return None
    q = np.array(rows[0]["series"]["q_true"])
    T = len(q)
    t = np.arange(T)
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 5.6), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1.25], "hspace": 0.18})
    ax = axes[0]
    for idx, lab, c in ((1, "erro X (bit-flip)", BLUE), (2, "erro Z (fase)", ORANGE), (3, "erro Y", AQUA)):
        ax.plot(t, q[:, idx], lw=2, color=c, label=lab, solid_capstyle="round")
    ax.set_ylabel("peso do erro no par bruto")
    ax.set_title("Drift rápido (semente 0): o tipo de erro dominante muda com o tempo", loc="left", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper left")
    style(ax)
    ax = axes[1]
    k = 15
    for p in ("Oracle (full)", "ACED", "Tomography 10% (full)", "DEJMPS R=3"):
        r = next((x for x in rows if x["policy"] == p), None)
        if r is None:
            continue
        g = np.convolve(r["series"]["goodput"], np.ones(k) / k, mode="same")
        ax.plot(t, g, lw=2, color=COLORS[p], label=PT[p], solid_capstyle="round",
                ls="--" if p.startswith("Oracle") else "-")
    ax.set_ylabel(f"goodput (média móvel {k} épocas)")
    ax.set_xlabel("época")
    ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="upper right")
    style(ax)
    return save(fig, "fig1_mechanism")


def fig_main(main):
    pols = ["ACED", "Tomography 10% (full)", "Distimation probes 10%", "DEJMPS R=3", "DEJMPS R=2"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw={"wspace": 0.25})
    x = np.arange(len(SCEN_ORDER))
    w = 0.16
    for i, p in enumerate(pols):
        m = [ratio_to_oracle(main, p, scenario=s) for s in SCEN_ORDER]
        v = [agg(main, "violation", policy=p, scenario=s) for s in SCEN_ORDER]
        off = (i - (len(pols) - 1) / 2) * w
        axes[0].bar(x + off, [100 * a[0] for a in m], w - 0.02, color=COLORS[p], label=PT[p])
        axes[0].errorbar(x + off, [100 * a[0] for a in m], yerr=[100 * a[1] for a in m],
                         fmt="none", ecolor=INK2, elinewidth=1, capsize=0)
        axes[1].bar(x + off, [100 * a[0] for a in v], w - 0.02, color=COLORS[p], label=PT[p])
    axes[0].axhline(100, color=INK2, lw=1)
    axes[0].text(len(SCEN_ORDER) - 0.5, 101.5, "oráculo = 100%", ha="right", fontsize=8, color=INK2)
    axes[0].set_ylabel("goodput / goodput do oráculo (%)")
    axes[0].set_title("Pares entregues com F ≥ 0,95 (por par bruto)", loc="left", fontsize=10.5)
    axes[1].set_ylabel("épocas violando a meta (%)")
    axes[1].set_title("Violações do alvo de fidelidade", loc="left", fontsize=10.5)
    for ax in axes:
        ax.set_xticks(x, [SCEN_TICK[s] for s in SCEN_ORDER], fontsize=9)
        style(ax)
    axes[0].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(1.1, -0.12), ncol=5)
    return save(fig, "fig2_main")


def fig_budget(bud):
    if not bud:
        return None
    pols = ["ACED", "Tomography 10% (full)", "Distimation probes 10%"]
    Ns = sorted({r["N"] for r in bud})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, s in zip(axes, ("fast_drift", "diurnal")):
        for p in pols:
            m = [ratio_to_oracle(bud, p, scenario=s, N=N) for N in Ns]
            ax.plot(Ns, [100 * a[0] for a in m], lw=2, color=COLORS[p], marker="o", ms=5,
                    mec="#fcfcfb", mew=1.5, label=PT[p])
        ax.axhline(100, color=INK2, lw=1)
        ax.set_xscale("log", base=2)
        ax.set_xticks(Ns, [str(n) for n in Ns])
        ax.set_xlabel("pares brutos por época (informação por tempo de drift)")
        ax.set_title(SCEN_PT[s], loc="left", fontsize=10.5)
        style(ax)
    axes[0].set_ylabel("goodput / oráculo (%)")
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(1.04, -0.2), ncol=3)
    return save(fig, "fig3_budget")


def fig_target(tgt):
    if not tgt:
        return None
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    Fts = sorted({r["F_target"] for r in tgt})
    for p, c in (("ACED", BLUE), ("Tomography 10% (full)", ORANGE),
                 ("Tomography 10% (DEJMPS depth)", YELLOW)):
        m = [ratio_to_oracle(tgt, p, F_target=F) for F in Fts]
        ax.plot(Fts, [100 * a[0] for a in m], lw=2, color=c, marker="o", ms=5,
                mec="#fcfcfb", mew=1.5, label=PT[p])
    ax.axhline(100, color=INK2, lw=1)
    ax.set_xticks(Fts, [f"{F:.2f}" for F in Fts])
    ax.set_xlabel("fidelidade-alvo F*")
    ax.set_ylabel("goodput / oráculo (%)")
    ax.set_title("Sensibilidade à meta (saltos + drift lento)", loc="left", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8)
    style(ax)
    return save(fig, "fig4_target")


def fig_mismatch(mis):
    if not mis:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"wspace": 0.25})
    ks = sorted({round(r["p2_true"] / r["p2_belief"], 2) for r in mis})
    series = (("ACED", BLUE, "-"), ("ACED self-calibrating", BLUE, "--"),
              ("Tomography 10% (full)", ORANGE, "-"), ("Tomography 10% (full) + device prior", ORANGE, "--"))
    for p, c, ls in series:
        if not any(r["policy"] == p for r in mis):
            continue
        g, v = [], []
        for k in ks:
            sub = [r for r in mis if round(r["p2_true"] / r["p2_belief"], 2) == k]
            g.append(100 * ratio_to_oracle(sub, p)[0])
            v.append(100 * agg(sub, "violation", policy=p)[0])
        mk = "o" if ls == "-" else "s"
        axes[0].plot(ks, g, lw=2, ls=ls, color=c, marker=mk, ms=5, mec="#fcfcfb", mew=1.5, label=PT[p])
        axes[1].plot(ks, v, lw=2, ls=ls, color=c, marker=mk, ms=5, mec="#fcfcfb", mew=1.5, label=PT[p])
    axes[0].axhline(100, color=INK2, lw=1)
    axes[0].set_ylabel("goodput / oráculo (%)")
    axes[1].set_ylabel("épocas violando F* (%)")
    for ax in axes:
        ax.set_xticks(ks, [f"{k:g}×" for k in ks])
        ax.set_xlabel("erro real do CNOT / erro assumido")
        style(ax)
    axes[0].set_title("Robustez a erro de calibração do dispositivo (saltos)", loc="left", fontsize=10.5)
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    return save(fig, "fig4b_mismatch")


def fig_ibm(ibm):
    if not ibm:
        return None
    rows = ibm["rows"]
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    meas = np.array([r["measured"] for r in rows])
    lo, hi = meas.min() - 0.03, meas.max() + 0.03
    ax.plot([lo, hi], [lo, hi], color=GRID, lw=1)
    for key, c, lab in (("ideal", ORANGE, "modelo sem ruído local"),
                        ("fitted", BLUE, "modelo com ruído efetivo (2 parâmetros)")):
        for split, mk in (("cal", "s"), ("test", "o")):
            sub = [r for r in rows if r["split"] == split]
            ax.scatter([r["measured"] for r in sub], [r[key] for r in sub], s=34, color=c,
                       marker=mk, edgecolors="#fcfcfb", linewidths=1.2,
                       label=f"{lab} — {'calibração' if split == 'cal' else 'teste'}")
    ax.set_xlabel("P(sucesso) medida no FakeTorino")
    ax.set_ylabel("P(sucesso) prevista")
    ax.set_title("Heralds no modelo de ruído IBM Heron", loc="left", fontsize=10.5)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    style(ax)
    return save(fig, "fig5_ibm")


def fig_ft(ft):
    if not ft:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, name in zip(axes, ("Y-biased", "Werner")):
        for sch, c, lab in (("adaptive", BLUE, "frames adaptativos (ACED)"),
                            ("dejmps", YELLOW, "DEJMPS (alternância fixa)"),
                            ("bbpssw", ORANGE, "BBPSSW (twirl de Werner)")):
            d = ft["ideal"][name][sch]
            e, c_ = np.array(d["eps"]), np.array(d["cost"])
            m = e > 1e-40
            ax.plot(c_[m], e[m], lw=2, color=c, marker="o", ms=4.5, mec="#fcfcfb", mew=1.2, label=lab)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("pares brutos consumidos por par entregue")
        ax.set_title({"Y-biased": "link com erro Y dominante", "Werner": "link isotrópico (Werner)"}[name],
                     loc="left", fontsize=10.5)
        style(ax)
    axes[0].set_ylabel("infidelidade lógica 1 − F")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    return save(fig, "fig6_ft")


# ---------------------------------------------------------------------------
def table_main(main):
    pols = ["Oracle (full)", "Oracle (DEJMPS depth)", "ACED", "ACED self-calibrating", "ACED depth-only",
            "ACED risk-neutral",
            "Tomography 10% (full)", "Tomography 10% (DEJMPS depth)", "Distimation probes 10%",
            "Static calibration", "DEJMPS R=2", "DEJMPS R=3", "BBPSSW R=3"]
    h = ["<table><thead><tr><th>Política</th>"]
    for s in SCEN_ORDER:
        h.append(f"<th>{SCEN_PT[s]}</th>")
    h.append("<th>média</th></tr></thead><tbody>")
    for p in pols:
        cls = ' class="hl"' if p == "ACED" else ""
        h.append(f"<tr{cls}><td>{PT[p]}</td>")
        gs = []
        for s in SCEN_ORDER:
            g = agg(main, "goodput", policy=p, scenario=s)[0]
            v = agg(main, "violation", policy=p, scenario=s)[0]
            gs.append(g)
            h.append(f"<td>{g:.3f}<span class='sub'> · {100 * v:.0f}%</span></td>")
        h.append(f"<td><b>{np.mean(gs):.3f}</b></td></tr>")
    h.append("</tbody></table>")
    return "".join(h)


def table_ft(ft):
    h = ["<table><thead><tr><th>Link</th><th>Alvo 1−F</th><th>Esquema</th><th>d mínimo</th>"
         "<th>Rodadas</th><th>Pares brutos / saída</th><th>Qubits físicos / nó</th></tr></thead><tbody>"]
    for name in ("anisotropic", "Y-biased"):
        for t in ("1e-04", "1e-06", "1e-10"):
            for sch, lab in (("adaptive", "ACED"), ("dejmps", "DEJMPS"), ("bbpssw", "BBPSSW")):
                d = ft["logical"][name][sch]["design"][t]
                nm = {"anisotropic": "anisotrópico", "Y-biased": "Y dominante"}[name]
                if d is None:
                    h.append(f"<tr><td>{nm}</td><td>{t}</td><td>{lab}</td><td colspan=4>não atinge em ≤ 12 rodadas</td></tr>")
                else:
                    h.append(f"<tr><td>{nm}</td><td>{t}</td><td>{lab}</td><td>{d['d']}</td><td>{d['rounds']}</td>"
                             f"<td>{d['raw_pairs_per_output']:.1f}</td><td>{d['physical_qubits_per_node']:,}</td></tr>")
    h.append("</tbody></table>")
    return "".join(h)


def main():
    main_rows, bud, tgt, mis = load("main") + load("main_extra"), load("budget"), load("target"), load("mismatch")
    ibm = json.loads((RES / "fake_ibm.json").read_text()) if (RES / "fake_ibm.json").exists() else None
    ft = json.loads((RES / "ft_analysis.json").read_text()) if (RES / "ft_analysis.json").exists() else None
    figs = {"mech": fig_mechanism(main_rows), "main": fig_main(main_rows), "budget": fig_budget(bud),
            "tgt": fig_target(tgt), "mis": fig_mismatch(mis), "ibm": fig_ibm(ibm), "ft": fig_ft(ft)}
    # headline numbers
    drift = [s for s in SCEN_ORDER if s != "static"]
    def mean_ratio(p, scen):
        return np.mean([ratio_to_oracle(main_rows, p, scenario=s)[0] for s in scen])
    nums = {
        "aced_drift": 100 * mean_ratio("ACED", drift),
        "tomo_drift": 100 * mean_ratio("Tomography 10% (full)", drift),
        "probe_drift": 100 * mean_ratio("Distimation probes 10%", drift),
        "dej3_drift": 100 * mean_ratio("DEJMPS R=3", drift),
        "dej2_drift": 100 * mean_ratio("DEJMPS R=2", drift),
        "dej2_viol_min": 100 * min(agg(main_rows, "violation", policy="DEJMPS R=2", scenario=s)[0] for s in SCEN_ORDER),
        "dej2_viol_max": 100 * max(agg(main_rows, "violation", policy="DEJMPS R=2", scenario=s)[0] for s in SCEN_ORDER),
        "dej3_viol_max": 100 * max(agg(main_rows, "violation", policy="DEJMPS R=3", scenario=s)[0] for s in SCEN_ORDER),
        "aced_viol_max": 100 * max(agg(main_rows, "violation", policy="ACED", scenario=s)[0] for s in SCEN_ORDER),
        "aced_static_over_orcdej": 100 * (agg(main_rows, "goodput", policy="ACED", scenario="static")[0]
                                          / agg(main_rows, "goodput", policy="Oracle (DEJMPS depth)", scenario="static")[0] - 1),
        "static_drift": 100 * mean_ratio("Static calibration", drift),
        "aced_static": 100 * ratio_to_oracle(main_rows, "ACED", scenario="static")[0],
        "aced_viol": 100 * np.mean([agg(main_rows, "violation", policy="ACED", scenario=s)[0] for s in drift]),
        "tomo_viol": 100 * np.mean([agg(main_rows, "violation", policy="Tomography 10% (full)", scenario=s)[0] for s in drift]),
        "neutral_viol": 100 * np.mean([agg(main_rows, "violation", policy="ACED risk-neutral", scenario=s)[0] for s in drift]),
        "neutral_drift": 100 * mean_ratio("ACED risk-neutral", drift),
        "depthonly_drift": 100 * mean_ratio("ACED depth-only", drift),
        "orcdej_drift": 100 * mean_ratio("Oracle (DEJMPS depth)", drift),
        "n_seeds": len({r["seed"] for r in main_rows}),
    }
    nums["gain_vs_tomo"] = 100 * (nums["aced_drift"] / nums["tomo_drift"] - 1)
    # where does ACED lose to the oracle? (seed-0 series of the drifting scenarios)
    shares = []
    for sc in ("slow_drift", "fast_drift", "diurnal"):
        o = next(r for r in main_rows if r["scenario"] == sc and r["seed"] == 0 and r["policy"] == "Oracle (full)")
        a = next(r for r in main_rows if r["scenario"] == sc and r["seed"] == 0 and r["policy"] == "ACED")
        od, og, ag = (np.array(o["series"]["depth"]), np.array(o["series"]["goodput"]),
                      np.array(a["series"]["goodput"]))
        gap = og.sum() - ag.sum()
        shares.append((og[od == 1] - ag[od == 1]).sum() / gap)
    nums["gap_share_depth1_min"], nums["gap_share_depth1_max"] = 100 * min(shares), 100 * max(shares)
    if bud:
        for p, k in (("ACED", "aced"), ("Tomography 10% (full)", "tomo")):
            for N in (64, 2048):
                nums[f"bud_{k}_{N}"] = 100 * np.mean([ratio_to_oracle(bud, p, scenario=sc, N=N)[0]
                                                      for sc in ("fast_drift", "diurnal")])
    if any(r["policy"] == "ACED self-calibrating" for r in main_rows):
        nums["autocal_drift"] = 100 * mean_ratio("ACED self-calibrating", drift)
        nums["autocal_all"] = 100 * mean_ratio("ACED self-calibrating", SCEN_ORDER)
        nums["aced_all"] = 100 * mean_ratio("ACED", SCEN_ORDER)
        nums["autocal_viol"] = 100 * np.mean([agg(main_rows, "violation", policy="ACED self-calibrating",
                                                  scenario=s)[0] for s in drift])
    if mis:
        def mm(p, k, key):
            sub = [r for r in mis if round(r["p2_true"] / r["p2_belief"], 2) == k]
            return 100 * (ratio_to_oracle(sub, p)[0] if key == "g" else agg(sub, "violation", policy=p)[0])
        for p, tag in (("ACED", "aced"), ("ACED self-calibrating", "autocal"),
                       ("Tomography 10% (full)", "tomo"), ("Tomography 10% (full) + device prior", "tomoprior")):
            for k in (0.5, 1.0, 1.5, 2.0):
                nums[f"mis_{tag}_{k}_g"] = mm(p, k, "g")
                nums[f"mis_{tag}_{k}_v"] = mm(p, k, "v")
    if tgt:
        for p, tag in (("ACED", "aced"), ("Tomography 10% (full)", "tomo")):
            for F in (0.93, 0.95, 0.97):
                nums[f"tgt_{tag}_{F}"] = 100 * ratio_to_oracle(tgt, p, F_target=F)[0]
                nums[f"tgtv_{tag}_{F}"] = 100 * agg(tgt, "violation", policy=p, F_target=F)[0]
        nums["tgtv_orcdej_0.97"] = 100 * agg(tgt, "violation", policy="Oracle (DEJMPS depth)", F_target=0.97)[0]
    (RES / "headline.json").write_text(json.dumps(nums, indent=2))
    html = build_html(figs, nums, table_main(main_rows) if main_rows else "", ibm, ft,
                      table_ft(ft) if ft else "", bud)
    (ROOT / "reports" / "aced_report.html").write_text(html)
    print(json.dumps(nums, indent=2))


def img(src, alt, narrow=False):
    if not src:
        return ""
    style = ' style="max-width:560px"' if narrow else ""
    return f'<figure{style}><img src="{src}" alt="{alt}"></figure>'


def build_html(f, n, tmain, ibm, ft, tft, bud):
    from report_text import render  # local module with the prose
    return render(f, n, tmain, ibm, ft, tft, bud, img)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    main()
