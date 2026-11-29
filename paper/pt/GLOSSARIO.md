# Translation rules (English LaTeX -> Brazilian Portuguese LaTeX), physics journal register

## LaTeX: change nothing except the prose
- Keep every LaTeX command, environment, \label, \cref/\Cref/\ref/\cite argument, macro (\nm..., \nr..., \nq..., \ACED{}, \Fs, \Pok, \todo, \E, \ket), equation and math content exactly as it is.
- Do not translate label names, citation keys, file names or code identifiers (\texttt{...}).
- Keep table and figure environments; translate caption prose only.
- Math: leave formulas unchanged, except that literal decimal numbers written in the text (not inside macros) use a decimal comma:
  - "0.95" -> "0{,}95" inside $...$;
  - "0,95" in plain text;
  - also "0.02~rad" -> "0,02~rad".
- Do NOT change numbers inside macros, labels, citations or code.
- Thousands separators: none.
- Output must compile. Escape "%" as "\%", as the source does.

## Terminology (use consistently)
herald(s) -> anúncio(s) (first occurrence in each document: "anúncios (\emph{heralds})") | heralded pair -> par anunciado
frame -> referencial | undetected error -> erro não detectado | detected error -> erro detectado
recurrence protocol/round -> protocolo/rodada de recorrência | round -> rodada | depth -> profundidade
distillation -> destilação | purification -> purificação | raw pairs -> pares brutos | kept pair -> par mantido
goodput -> vazão útil | yield -> rendimento | target (fidelity) -> alvo (de fidelidade) | risk budget -> orçamento de risco | risk level -> nível de risco
violation -> violação | violation rate -> taxa de violação | shortfall -> déficit
chance constraint / chance-constrained -> restrição probabilística / com restrição probabilística
planner -> planejador | particle filter -> filtro de partículas | posterior -> posterior (a posteriori) | prior -> prior (a priori)
oracle -> oráculo | depth rule -> regra de profundidade | fixed schedule -> esquema fixo | best fixed schedule chosen in hindsight -> melhor esquema fixo escolhido a posteriori
epoch -> época | seed -> semente | run -> execução | cell -> célula | paired -> pareado
stress case -> caso de estresse | weak anisotropy -> anisotropia fraca | drift/drifting -> deriva/que deriva
regime map -> mapa de regimes | hybrid -> híbrido | sacrificed pairs -> pares sacrificados
tomography -> tomografia | compensation/compensator -> compensação/compensador | reference light -> luz de referência
abstention/abstain -> abstenção/abster-se | certification -> certificação | frame coverage -> cobertura de referenciais
device-aware -> ciente do dispositivo | device -> dispositivo | readout -> leitura | parity bias -> viés de paridade
narrowband -> banda estreita | broadband -> banda larga | memory -> memória | dephasing -> desfasamento | depolarization -> despolarização
polarization-mode dispersion (PMD) -> dispersão dos modos de polarização (PMD)
Supplemental Material (SM) -> Material Suplementar (MS); "SM \cref{S-...}" -> "MS \cref{S-...}"; "main \cref{M-...}" -> "texto principal, \cref{M-...}"
analysis plan / pre-specified -> plano de análise / pré-especificado
development seeds / held-out seeds / fresh seeds -> sementes de desenvolvimento / sementes reservadas / sementes novas
bootstrap, Holm, Wilcoxon, Kalman, particle, NISQ, BSM, LCB, TOST, DEJMPS, BBPSSW, SeQUeNCe, IBM -> keep as is
controller -> controlador | deployable configuration -> configuração implantável | safeguards -> salvaguardas
points (of the oracle's goodput) -> pontos (percentuais da vazão útil do oráculo) | pairs per 100 -> pares por 100
Lemma/Proposition/Remark -> handled by cleveref (do not write names manually)

## Style
- Brazilian Portuguese, formal scientific register, active voice where natural, same meaning.
- Keep sentence-level structure close to the original.
- Do not add or remove content.
- Do not translate proper names or paper titles in text.
