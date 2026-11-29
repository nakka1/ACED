"""Report for the standalone validation of ACED (SeQUeNCe + density-matrix truth)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
from make_report import BLUE, GRID, INK, INK2, ORANGE, save, style  # noqa: E402

RES = ROOT / "results"
GRAY = "#9a9994"

PT = {
    "Omniscient until-target (DEJMPS)": "DEJMPS até a meta (fidelidade verdadeira, onisciente)",
    "Oracle (raw state known)": "Oráculo (conhece o estado bruto)",
    "ACED": "ACED",
    "ACED self-calibrating": "ACED autocalibrante",
    "ACED without storage model": "ACED sem termo de armazenamento",
    "ACED wrong gate-noise structure": "ACED com modelo de porta errado",
    "Tomography 10%": "Tomografia 10%",
    "DEJMPS R=2": "DEJMPS R=2 fixo",
    "DEJMPS R=3": "DEJMPS R=3 fixo",
}
ORDER = list(PT)
REG_PT = {"benign": "memória boa (T = 1 s)", "ageing": "envelhecimento (T = 100 ms)"}


def agg(rows, key, **f):
    v = [r[key] for r in rows if all(r[k] == x for k, x in f.items())]
    return (float(np.mean(v)), float(np.std(v) / np.sqrt(len(v))), len(v)) if v else (np.nan, np.nan, 0)


def pooled(rows, **f):
    """Pooled goodput and violation over runs (sum of pairs)."""
    sel = [r for r in rows if all(r[k] == x for k, x in f.items())]
    raw = sum(r["raw"] for r in sel)
    good = sum(r["good"] for r in sel)
    deliv = sum(r["delivered"] for r in sel)
    return {"goodput": good / max(raw, 1), "violation": (deliv - good) / max(deliv, 1),
            "good_rate": good / max(len(sel), 1), "n": len(sel)}


def fig_openloop(ol):
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    meas = np.array([r["F_meas"] for r in ol])
    lo, hi = meas.min() - 0.01, max(meas.max(), max(r["F_model_noage"] for r in ol)) + 0.01
    ax.plot([lo, hi], [lo, hi], color=GRID, lw=1)
    for key, c, mk, lab in (("F_model_noage", ORANGE, "o", "modelo sem armazenamento"),
                            ("F_model_storage", BLUE, "s", "modelo com tempo de armazenamento")):
        ax.scatter(meas, [r[key] for r in ol], s=40, color=c, marker=mk, edgecolors="#fcfcfb",
                   linewidths=1.2, label=lab)
    ax.set_xlabel("fidelidade entregue medida no SeQUeNCe")
    ax.set_ylabel("fidelidade prevista pelo ACED")
    ax.set_title("Malha aberta: previsão vs. SeQUeNCe", loc="left", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    style(ax)
    return save(fig, "val1_openloop")


def fig_closed(cl):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), gridspec_kw={"wspace": 0.08, "hspace": 0.35,
                                                                       "width_ratios": [1.6, 1]})
    pols = [p for p in ORDER if any(r["policy"] == p for r in cl)]
    y = np.arange(len(pols))[::-1]
    for i, reg in enumerate(("benign", "ageing")):
        g = [pooled(cl, regime=reg, policy=p)["goodput"] for p in pols]
        v = [100 * pooled(cl, regime=reg, policy=p)["violation"] for p in pols]
        cols = [BLUE if p.startswith("ACED") else GRAY for p in pols]
        axes[i, 0].barh(y, g, height=0.62, color=cols)
        axes[i, 1].barh(y, v, height=0.62, color=[ORANGE if x > 10 else GRAY for x in v])
        for yy, gv in zip(y, g):
            axes[i, 0].text(gv + 0.003, yy, f"{gv:.3f}", va="center", fontsize=8, color=INK2)
        for yy, vv in zip(y, v):
            axes[i, 1].text(vv + 0.8, yy, f"{vv:.1f}%", va="center", fontsize=8, color=INK2)
        axes[i, 0].set_yticks(y, [PT[p] for p in pols], fontsize=8.5)
        axes[i, 1].set_yticks(y, [""] * len(pols))
        axes[i, 0].set_title(f"{REG_PT[reg]}: pares com F ≥ 0,95 por par bruto", loc="left", fontsize=10)
        axes[i, 1].set_title("% entregues abaixo da meta", loc="left", fontsize=10)
        axes[i, 1].axvline(10, color=GRID, lw=1)
        for ax in axes[i]:
            style(ax)
            ax.xaxis.grid(True, color=GRID, lw=1)
            ax.yaxis.grid(False)
        axes[i, 0].set_xlim(0, max(g) * 1.18)
        axes[i, 1].set_xlim(0, max(max(v) * 1.25, 12))
    return save(fig, "val2_closed")


def table_openloop(ol):
    h = ["<table class='wrap'><thead><tr><th>Regime</th><th>Frames (erro não detectado)</th><th>Herald medido</th>"
         "<th>Herald previsto</th><th>F medida</th><th>F prevista sem / com armazenamento</th></tr></thead><tbody>"]
    for r in ol:
        hm = " · ".join(f"{x:.3f}" for x in r["herald_meas"])
        hp = " · ".join(f"{x:.3f}" for x in r["herald_model_storage"])
        h.append(f"<tr><td>{r['regime']}</td><td>{' → '.join(n.replace('U=', '') for n in r['frame_names'])}</td>"
                 f"<td>{hm}</td><td>{hp}</td><td>{r['F_meas']:.4f} <span class='sub'>± {r['F_meas_se']:.4f}</span></td>"
                 f"<td>{r['F_model_noage']:.4f} / <b>{r['F_model_storage']:.4f}</b></td></tr>")
    h.append("</tbody></table>")
    return "".join(h)


def table_closed(cl):
    pols = [p for p in ORDER if any(r["policy"] == p for r in cl)]
    h = ["<table><thead><tr><th>Política</th>"]
    for reg in ("benign", "ageing"):
        h.append(f"<th>{'memória boa' if reg == 'benign' else 'envelhecimento'}: goodput · violações</th>")
    h.append("</tr></thead><tbody>")
    for p in pols:
        cls = ' class="hl"' if p == "ACED self-calibrating" else ""
        h.append(f"<tr{cls}><td>{PT[p]}</td>")
        for reg in ("benign", "ageing"):
            s = pooled(cl, regime=reg, policy=p)
            h.append(f"<td>{s['goodput']:.3f}<span class='sub'> · {100 * s['violation']:.1f}%</span></td>")
        h.append("</tr>")
    h.append("</tbody></table>")
    return "".join(h)


def table_physics(ph):
    rows = ph["closed_loop"]
    pols = []
    for r in rows:
        if r["policy"] not in pols:
            pols.append(r["policy"])
    names = {"Oracle (Pauli model)": "Oráculo (modelo de Pauli)", "ACED": "ACED", "Tomography 10%": "Tomografia 10%",
             "DEJMPS R=3": "DEJMPS R=3 fixo", "Oracle + margin 0.005": "Oráculo + margem 0,005",
             "ACED + margin 0.005": "ACED + margem 0,005"}
    h = ["<table><thead><tr><th>Política</th><th>Goodput</th><th>Épocas violando F*</th></tr></thead><tbody>"]
    for p in pols:
        cls = ' class="hl"' if p.startswith("ACED") else ""
        g = agg(rows, "goodput", policy=p)[0]
        v = agg(rows, "violation", policy=p)[0]
        h.append(f"<tr{cls}><td>{names.get(p, p)}</td><td>{g:.4f}</td><td>{100 * v:.1f}%</td></tr>")
    h.append("</tbody></table>")
    return "".join(h)


def table_rerun(v1, v2):
    keys = [("aced_drift", "ACED, % do oráculo (drift)"), ("tomo_drift", "Tomografia 10%, % do oráculo"),
            ("aced_static", "ACED, % do oráculo (estático)"), ("aced_viol", "ACED, violações (drift) %"),
            ("gain_vs_tomo", "Ganho vs tomografia %"), ("mis_aced_1.5_g", "ACED com CNOT 1,5× pior, % do oráculo"),
            ("mis_autocal_1.5_g", "ACED autocalibrante com CNOT 1,5× pior, %"),
            ("tgtv_aced_0.93", "ACED, violações com F* = 0,93 %")]
    h = ["<table><thead><tr><th>Métrica</th><th>Rodada 1</th><th>Com correção do planejador</th></tr></thead><tbody>"]
    for k, lab in keys:
        a, b = v1.get(k), v2.get(k)
        if a is None or b is None:
            continue
        h.append(f"<tr><td>{lab}</td><td>{a:.1f}</td><td><b>{b:.1f}</b></td></tr>")
    h.append("</tbody></table>")
    return "".join(h)


def main():
    ol = json.loads((RES / "seq_openloop.json").read_text())
    cl = json.loads((RES / "seq_closedloop.json").read_text())
    ph = json.loads((RES / "physics_stress.json").read_text())
    v1 = json.loads((RES / "headline_v1.json").read_text())
    v2 = json.loads((RES / "headline.json").read_text())
    figs = {"ol": fig_openloop(ol), "cl": fig_closed(cl)}
    n = {}
    for reg in ("benign", "ageing"):
        for p in ORDER:
            s = pooled(cl, regime=reg, policy=p)
            n[f"{reg}|{p}"] = s
    ol_noage = [r for r in ol if r["T2"] > 1]
    ol_age = [r for r in ol if r["T2"] < 1]
    n["ol_noage_maxdF"] = max(abs(r["F_meas"] - r["F_model_noage"]) for r in ol_noage)
    n["ol_age_maxdF_noage"] = max(abs(r["F_meas"] - r["F_model_noage"]) for r in ol_age)
    n["ol_age_maxdF_storage"] = max(abs(r["F_meas"] - r["F_model_storage"]) for r in ol_age)
    z = []
    for r in ol:
        for k, (pm, nn) in enumerate(zip(r["herald_meas"], r["herald_n"])):
            pp = r["herald_model_storage"][k]
            z.append((pm - pp) / np.sqrt(pp * (1 - pp) / nn))
    n["herald_z_max"] = float(np.max(np.abs(z)))
    n["herald_z_rms"] = float(np.sqrt(np.mean(np.square(z))))
    n["seeds"] = len({r["seed"] for r in cl})
    n["epochs"] = len(cl[0]["series"]["good"]) if cl else 0
    from validation_text import render
    html = render(figs, n, ph, table_openloop(ol), table_closed(cl), table_physics(ph), table_rerun(v1, v2), v1, v2)
    (ROOT / "reports" / "aced_validacao_isolada.html").write_text(html)
    (RES / "validation_headline.json").write_text(json.dumps(
        {k: v for k, v in n.items() if not isinstance(v, dict)} |
        {k: v for k, v in n.items() if isinstance(v, dict)}, indent=1, default=float))
    print("ok")


if __name__ == "__main__":
    main()
