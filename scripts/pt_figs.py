"""Portuguese figures: import this module before a figure script runs (see run_pt_figs.sh).

It patches matplotlib so that
  * every text string is translated with the phrase table below and decimal points become commas;
  * figures saved under paper/figures/ go to paper/figures_pt/ instead, and other image files are not written.
Untranslated strings that contain letters are logged to results/pt_untranslated.txt.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.figure  # noqa: E402
import matplotlib.text  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "results" / "pt_untranslated.txt"
SEEN: set[str] = set()

EXACT = {"low": "baixa", "fast": "rápida", "slow": "lenta", "ideal": "ideal", "noisy": "ruidoso"}
PHRASES = [
    ("(a) drift of the 14.4-km fibre", "(a) deriva da fibra de 14,4 km"),
    ("(b) residual per 60-s epoch after compensation", "(b) resíduo por época de 60 s após a compensação"),
    ("time since compensation (s)", "tempo desde a compensação (s)"), ("residual infidelity", "infidelidade residual"),
    ("epoch residual", "resíduo da época"), ("date (February 2023)", "data (fevereiro de 2023)"),
    ("reference every 10 min", "referência a cada 10 min"), ("reference every minute", "referência a cada minuto"),
    ("day (08–18 h)", "dia (8–18 h)"), ("night", "noite"), ("median", "mediana"),
    ("90th percentile", "percentil 90"), ("99th percentile", "percentil 99"),
    ("gain over best fixed schedule\n(points of the oracle's goodput)",
     "ganho sobre o melhor esquema fixo\n(pontos da vazão útil do oráculo)"),
    ("tomography (6 pairs) + heralds", "tomo. (6 pares) + anúncios"),
    ("omniscient (DEJMPS to target)", "onisciente (DEJMPS até o alvo)"),
    ("In-band distimation", "Distimação intrabanda"), ("Probe rounds", "Rodadas de sondagem"),
    ("Probes 10% (Bayesian)", "Sondas 10% (bayesiano)"), ("Static calibration", "Calibração estática"),
    ("first frame cycled", "primeiro referencial ciclado"), ("of chosen action", "da ação escolhida"),
    ("observed frequency", "frequência observada"), ("residual, common $\\beta$", "resíduo, $\\beta$ comum"),
    ("frame / undetected error", "referencial / erro não detectado"), ("undetected error", "erro não detectado"),
    ("equal $x$ bits", "bits $x$ iguais"), ("different $x$ bits", "bits $x$ diferentes"),
    ("model, no storage", "modelo, sem armazenamento"), ("model, storage times", "modelo, tempos de armazenamento"),
    ("no ageing", "sem envelhecimento"), ("delivered $F$", "$F$ entregue"), ("ACED depth", "profundidade do ACED"),
    ("realized violation rate", "taxa de violação realizada"), ("violation rate", "taxa de violação"),
    ("raw pairs per epoch", "pares brutos por época"), ("pairs per epoch", "pares por época"), ("per s", "por s"),
    ("goodput / oracle", "vazão útil / oráculo"), ("break-even", "ponto de equilíbrio"), ("isotropic", "isotrópico"),
    ("input fidelity", "fidelidade de entrada"), ("round hurts", "rodada piora"), ("round helps", "rodada ajuda"),
    ("readout error", "erro de leitura"), ("herald probability", "probabilidade do anúncio"),
    ("per herald", "por anúncio"), ("parity bias", "viés de paridade"), ("tracking error", "erro de rastreamento"),
    ("depth rule", "regra de profundidade"), ("anisotropy", "anisotropia"), ("target", "alvo"),
    ("fast drift", "deriva rápida"), ("slow drift", "deriva lenta"), ("jumps", "saltos"), ("diurnal", "diurno"),
    ("static", "estático"), ("coverage", "cobertura"), ("device-aware", "ciente do disp."), ("robust", "robusto"),
    ("Tomography", "Tomografia"), ("tomography", "tomografia"), ("heralds", "anúncios"), ("herald", "anúncio"),
    ("Oracle", "Oráculo"), ("oracle", "oráculo"), ("goodput", "vazão útil"), ("pairs", "pares"),
    ("epoch", "época"), ("delivered", "entregue"), ("predicted", "previsto"), ("measured", "medido"),
    ("model", "modelo"), ("density", "densidade"), ("round", "rodada"), ("fidelity", "fidelidade"),
    ("frames", "referenciais"), ("frame", "referencial"),
]
PHRASES.sort(key=lambda x: -len(x[0]))
_RX = [(re.compile(r"(?<![A-Za-z\\])" + re.escape(a) + r"(?![A-Za-z])"), b) for a, b in PHRASES]


def translate(s: str) -> str:
    if s is None:
        return s
    if s in EXACT:
        out = EXACT[s]
    else:
        out = s
        for rx, b in _RX:
            out = rx.sub(lambda m, b=b: b, out)
    if out == s and re.search(r"[A-Za-z]{3,}", s) and s not in SEEN and "mathdefault" not in s:
        SEEN.add(s)
        with open(LOG, "a") as f:
            f.write(repr(s) + "\n")
    parts = re.split(r"(\$[^$]*\$)", out)
    parts = [re.sub(r"(?<=\d)\.(?=\d)", "{,}", p) if p.startswith("$") else re.sub(r"(?<![A-Za-z])\.(?=\d)", ",", p)
             for p in parts]
    return "".join(parts)


_orig_set_text = matplotlib.text.Text.set_text


def _set_text(self, s):
    return _orig_set_text(self, translate(str(s)) if s is not None else s)


matplotlib.text.Text.set_text = _set_text

_orig_savefig = matplotlib.figure.Figure.savefig


def _savefig(self, fname, *a, **k):
    p = Path(str(fname))
    if p.parent.name == "figures" and p.parent.parent.name == "paper":
        q = p.parent.parent / "figures_pt" / p.name
        q.parent.mkdir(exist_ok=True)
        return _orig_savefig(self, q, *a, **k)
    return None                     # do not overwrite other outputs (PNG copies in results/)


matplotlib.figure.Figure.savefig = _savefig
os.environ["ACED_LANG"] = "pt"
