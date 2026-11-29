"""Portuguese version of the paper: numbers, tables and the two LaTeX documents.

Inputs : paper/numbers*.tex, paper/table_*.tex (English, generated), translated body chunks in paper/pt/*.tex
Outputs: paper/numbers*_pt.tex, paper/table_*_pt.tex, paper/main_pt.tex, paper/supplement_pt.tex
Figures: run the figure scripts with ACED_LANG=pt (see scripts/pt_figs.py) -> paper/figures_pt/
"""
from __future__ import annotations

import re
from pathlib import Path

PAP = Path(__file__).resolve().parents[1] / "paper"

DEC = re.compile(r"(?<=\d)\.(?=\d)")
CI_BR = re.compile(r"\[([^\[\],]+), ([^\[\],]+)\]")

MACRO_WORDS = [
    (" to ", " a "), ("one DEJMPS round", "uma rodada DEJMPS"), ("two DEJMPS rounds", "duas rodadas DEJMPS"),
    ("three DEJMPS rounds", "três rodadas DEJMPS"), ("raw delivery", "entrega bruta"), ("fast drift", "deriva rápida"),
    ("slow drift", "deriva lenta"), ("jumps", "saltos"), ("diurnal", "diurno"),
]
NUMWORDS = {"Zero": "Nenhuma", "One": "Uma", "Two": "Duas", "Three": "Três", "Four": "Quatro", "Five": "Cinco",
            "Six": "Seis", "Seven": "Sete", "Eight": "Oito", "Nine": "Nove"}

TABLE_PHRASES = [
    ("Omniscient, DEJMPS until target", "Onisciente, DEJMPS até o alvo"),
    ("device-aware, plan delayed one epoch", "ciente do disp., plano atrasado uma época"),
    ("Oracle, DEJMPS frames only", "Oráculo, só referenciais DEJMPS"),
    ("DEJMPS frames only", "só referenciais DEJMPS"),
    ("Tomography (6 pairs) + heralds", "Tomografia (6 pares) + anúncios"),
    ("Tomography (3 pairs) + heralds", "Tomografia (3 pares) + anúncios"),
    ("Tomography 10\\% + heralds, dev.-aware", "Tomografia 10\\% + anúncios, ciente do disp."),
    ("heralds", "anúncios"), ("Tomography", "Tomografia"), ("tomography", "tomografia"),
    ("Depth rule, all frames", "Regra de profundidade, todos os referenciais"),
    ("Depth rule (3 pairs)", "Regra de profundidade (3 pares)"),
    ("depth rule, margin", "regra de profundidade, margem"), ("Depth rule", "Regra de profundidade"),
    ("Raw delivery", "Entrega bruta"), ("Oracle (true device)", "Oráculo (disp.\\ verdadeiro)"),
    ("Oracle (nominal device)", "Oráculo (dispositivo nominal)"), ("Oracle (state known)", "Oráculo (estado conhecido)"),
    ("Oracle (raw state known)", "Oráculo (estado bruto conhecido)"), ("Oracle (twirled model)", "Oráculo (modelo com twirling)"),
    ("Oracle, true model", "Oráculo, modelo verdadeiro"), ("Oracle + margin", "Oráculo + margem"), ("Oracle", "Oráculo"),
    ("\\quad + full device calibration", "\\quad + calib.\\ completa do disp."),
    ("\\quad + kept-pair calibration", "\\quad + calib.\\ do par mantido"),
    ("frame-wise + kept-pair cal.\\ ($-20\\%$)", "por referencial + cal.\\ do par mantido ($-20\\%$)"),
    ("robust, frame-wise + kept-pair cal.", "robusto, por referencial + cal.\\ do par mantido"),
    ("kept-pair calibration", "calibração do par mantido"), ("frame-wise", "por referencial"),
    ("device calibrated locally", "dispositivo calibrado localmente"), ("device calibrated", "dispositivo calibrado"),
    ("robust dev.-aware", "robusto ciente do disp."), ("dev.-aware", "ciente do disp."),
    ("robust, device-aware", "robusto, ciente do dispositivo"), ("device-aware", "ciente do dispositivo"),
    ("certification", "certificação"), ("periodic tomografia", "tomografia periódica"),
    ("prior $\\ge1$", "prior $\\ge1$"), ("frame coverage, 1 in", "cobertura de referenciais, 1 em"),
    ("frame coverage 1 in", "cobertura de referenciais 1 em"), ("first frame cycled", "primeiro referencial ciclado"),
    ("one-epoch delay", "atraso de uma época"), ("risk-neutral planner", "planejador neutro ao risco"),
    ("risk-neutral", "neutro ao risco"), ("lower bound", "limite inferior"), ("robust (abstention + bound", "robusto (abstenção + limite"),
    ("abstention", "abstenção"), ("periodic", "periódica"), ("fixed step", "passo fixo"), ("Thompson sampling", "amostragem de Thompson"),
    ("no storage model", "sem modelo de armazenamento"), ("wrong gate-noise model", "modelo de ruído de porta errado"),
    ("In-band distimation", "Distimação intrabanda"), ("Probe inversion", "Inversão de sondas"), ("Probe rounds", "Rodadas de sondagem"),
    ("Static calibration", "Calibração estática"), ("fixed drift step", "passo de deriva fixo"), ("plan samples $M$", "amostras do plano $S$"),
    ("particles $K$", "partículas $K$"), ("rejuvenation", "rejuvenescimento"), ("risk level", "nível de risco"),
    ("correlated pairs", "pares correlacionados"), ("device errors", "erros do disp."), ("heavy-tailed drift", "deriva de cauda pesada"),
    ("jumps every 15 epochs", "saltos a cada 15 épocas"), ("drift $\\times2$", "deriva $\\times2$"),
    ("hardware (frames) device", "dispositivo hardware (referenciais)"), ("hardware-like device", "dispositivo tipo hardware"),
    ("hardware (frames)", "hardware (referenciais)"), ("hardware-like", "tipo hardware"),
    ("stress, ", "estresse, "), ("weak, ", "fraca, "), ("correlated", "correlacionados"), ("device $\\times", "dispositivo $\\times"),
    ("margin", "margem"), ("forget", "esquecimento"), ("robust", "robusto"), ("tomografia 10\\%", "tomografia 10\\%"),
    ("tomografia 5\\%", "tomografia 5\\%"), ("none", "nenhuma"), ("ideal", "ideal"), ("raw ($R=0$)", "bruto ($R=0$)"),
    ("oracle", "oráculo"), ("LCB, abst., cov.", "LCB, abst., cob."), ("abst., cov.", "abst., cob."), ("cert.", "cert."),
    ("EKF, passo fixo", "EKF, passo fixo"), ("$M=512$", "$S=512$"), ("deploy", "deploy"),
]


def dec(s):
    s = CI_BR.sub(lambda m: f"[{m.group(1)}; {m.group(2)}]" if re.search(r"\d", m.group(0)) else m.group(0), s)
    return DEC.sub("{,}", s)


def numbers():
    for name in ("numbers", "numbers_rev2", "numbers_rev4", "numbers_rev7"):
        out = []
        for line in (PAP / f"{name}.tex").read_text().splitlines():
            m = re.match(r"(\\newcommand\{\\\w+\}\{)(.*)(\})$", line)
            if not m:
                out.append(line)
                continue
            v = m.group(2)
            if v in NUMWORDS:
                v = NUMWORDS[v]
            elif v == "yes":
                v = "sim"
            elif v == "no":
                v = "não"
            for a, b in MACRO_WORDS:
                v = v.replace(a, b)
            if "\\texttt" not in v:
                v = dec(v)
            out.append(m.group(1) + v + m.group(3))
        (PAP / f"{name}_pt.tex").write_text("\n".join(out) + "\n")


def tables():
    for f in PAP.glob("table_*.tex"):
        if f.stem.endswith("_pt"):
            continue
        s = f.read_text()
        for a, b in TABLE_PHRASES:
            s = s.replace(a, b)
        s = "\n".join(dec(l) if "addlinespace" not in l else l for l in s.splitlines())
        (PAP / f"{f.stem}_pt.tex").write_text(s + "\n")


PREAMBLE_EXTRA = r"""\usepackage[brazilian]{babel}
"""
CREF_PT = r"""\makeatletter\def\Dated@name{Data: }\makeatother
\crefname{section}{Seção}{Seções}\Crefname{section}{Seção}{Seções}
\crefname{subsection}{Seção}{Seções}\Crefname{subsection}{Seção}{Seções}
\crefname{appendix}{Apêndice}{Apêndices}\Crefname{appendix}{Apêndice}{Apêndices}
\crefname{figure}{Fig.}{Figs.}\Crefname{figure}{Figura}{Figuras}
\crefname{table}{Tabela}{Tabelas}\Crefname{table}{Tabela}{Tabelas}
\crefname{equation}{Eq.}{Eqs.}\Crefname{equation}{Equação}{Equações}
\crefname{proposition}{Proposição}{Proposições}\Crefname{proposition}{Proposição}{Proposições}
\crefname{lemma}{Lema}{Lemas}\Crefname{lemma}{Lema}{Lemas}
\crefname{enumi}{item}{itens}\Crefname{enumi}{Item}{Itens}
\crefname{algorithm}{Algoritmo}{Algoritmos}
\crefname{ALC@unique}{linha}{linhas}
\newtheorem{proposition_pt}{Proposição}
"""


def pt_preamble(src, ext_prefix, ext_doc):
    pre = src.split("\\begin{document}")[0]
    pre = pre.replace("\\usepackage[utf8]{inputenc}", "\\usepackage[utf8]{inputenc}\n" + PREAMBLE_EXTRA)
    for n in ("numbers", "numbers_rev2", "numbers_rev4", "numbers_rev7"):
        pre = pre.replace(f"\\input{{{n}.tex}}", f"\\input{{{n}_pt.tex}}")
    pre = re.sub(r"\\externaldocument\[(\w)-\]\{\w+\}", f"\\\\externaldocument[{ext_prefix}-]{{{ext_doc}}}", pre)
    pre = pre.replace("\\newtheorem{proposition}{Proposition}", "\\newtheorem{proposition}{Proposição}")
    pre = pre.replace("\\newtheorem{lemma}{Lemma}", "\\newtheorem{lemma}{Lema}")
    pre = pre.replace("\\newtheorem{corollary}{Corollary}", "\\newtheorem{corollary}{Corolário}")
    pre = pre.replace("\\newtheorem{definition}{Definition}", "\\newtheorem{definition}{Definição}")
    pre = pre.replace("\\newtheorem*{remark}{Remark}", "\\newtheorem*{remark}{Observação}")
    pre += CREF_PT.replace("\\newtheorem{proposition_pt}{Proposição}\n", "")
    return pre


def body_pt(txt):
    txt = re.sub(r"\\input\{(table_\w+)\.tex\}", r"\\input{\1_pt.tex}", txt)
    txt = txt.replace("{figures/", "{figures_pt/")
    return txt


def documents():
    pt = PAP / "pt"
    main_en = (PAP / "main.tex").read_text()
    sup_en = (PAP / "supplement.tex").read_text()
    main = pt_preamble(main_en, "S", "supplement_pt") + body_pt((pt / "m1_pt.tex").read_text() + "\n"
                                                                + (pt / "m2_pt.tex").read_text())
    sup = pt_preamble(sup_en, "M", "main_pt") + body_pt("".join((pt / f"s{i}_pt.tex").read_text() + "\n"
                                                                for i in range(1, 5)))
    main = main.replace("\\begin{tabular}{lcccc}\nControlador & vazão útil", "\\setlength{\\tabcolsep}{2.5pt}\n\\begin{tabular}{lcccc}\nControlador & vazão útil")
    sup = sup.replace("\\footnotesize\\setlength{\\tabcolsep}{4pt}", "\\scriptsize\\setlength{\\tabcolsep}{3pt}")
    sup = sup.replace("\\footnotesize\n\\begin{tabular}{lcccccc}\nControlador & disp.", "\\scriptsize\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{lcccccc}\nControlador & disp.")
    (PAP / "main_pt.tex").write_text(main)
    (PAP / "supplement_pt.tex").write_text(sup)


if __name__ == "__main__":
    numbers()
    tables()
    documents()
    print("pt: ok")
