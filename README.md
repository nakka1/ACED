# ACED — Adaptive Closed-loop Entanglement Distillation
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24650259.svg)](https://doi.org/10.5281/zenodo.24650259)


Destilação de emaranhamento por recorrência que **aprende o ruído do link com os próprios heralds**
(bits de sucesso/falha que toda rodada já produz) e, a cada época, escolhe o **frame bilocal de Clifford**
(qual erro X/Y/Z fica sem detecção) e a **profundidade** que maximizam os pares entregues acima de uma
fidelidade‑alvo F*, com restrição de risco P(F ≥ F*) ≥ 1 − δ. Nenhum par é sacrificado para estimação.

Relatórios: `reports/aced_report.html` (protótipo + benchmark, v2) e
`reports/aced_validacao_isolada.html` (validação isolada no SeQUeNCe e com verdade por matriz densidade).

**Artigo:** `paper/main.tex` (revtex4-2, PRA) → `paper/main.pdf`. Todo número do texto vem de
`paper/numbers.tex`, gerado por `scripts/make_paper_figures.py` a partir de `results/*.json`
(nunca edite `numbers.tex` ou `table_*.tex` à mão). Pendências marcadas em vermelho com `\todo{}`.

## Estrutura

```
aced/
  bell.py       álgebra Bell-diagonal, 6 frames, mapa de recorrência exato com ruído local
                (p1, p2, pm, pmem; escalares ou por partícula), taxa de chave, hashing
  link.py       modelos de link com drift (rotação de polarização twirlada + despolarização + defasagem)
  planner.py    espaço de ações (frames × profundidade) e avaliação vetorizada de F e rendimento
  filter.py     filtro de partículas: taxa de drift auto-ajustável, heralds / sondas / tomografia,
                opção autocalibrante (fatores de p2 e pm do dispositivo)
  policies.py   ACED e baselines (oráculo, estático, DEJMPS/BBPSSW fixos, tomografia, distimação)
  sim.py        simulador Monte Carlo por época
  circuits.py   circuitos Qiskit: validação por matriz densidade e circuitos executáveis de herald
  ft.py         análise no regime tolerante a falhas (surface code, custo em pares brutos)
  dmtruth.py    "verdade" por matriz densidade: erros coerentes sem twirl, amplitude damping
  compensation.py  compensação por unitária local (Kabsch), canal PMD, compensador tomográfico
  gaussfilter.py   baseline paramétrico: filtro de Kalman estendido iterado (mesma interface do filtro de partículas)
aced_seq/       ACED dentro do SeQUeNCe 1.2 (standalone, sem qnet_autopilot)
  bridge.py     conversão de convenções; rodada de qualquer frame com a aritmética DEJMPS_BDS do SeQUeNCe
  harness.py    rede de 2 roteadores + BSM (single-heralded), apps líder/seguidor, link com drift, relógio de épocas
scripts/
  run_benchmark.py      benchmark multi-semente (main, main_extra, budget, target, mismatch)
  run_fake_ibm.py       heralds no modelo de ruído IBM Heron (FakeTorino) ou hardware real
  run_ft_analysis.py    regime tolerante a falhas
  make_report.py        figuras + relatório HTML
  run_sequence_validation.py   validação no SeQUeNCe (malha aberta e fechada)  [Python ≥ 3.12]
  run_physics_stress.py        erros coerentes e amplitude damping (verdade por matriz densidade)
  make_validation_report.py    relatório da validação isolada
  run_paper_benchmark.py       benchmark do artigo: main / sensitivity / budget (18 políticas, 12 sementes)
  run_calibration.py           calibração do P(ok) (variantes com e sem incerteza do dispositivo)
  run_sequence_paper.py        varredura T2 × L no SeQUeNCe                      [Python ≥ 3.12]
  make_paper_figures.py        figuras, tabelas, estatística (bootstrap, Wilcoxon/Holm) e numbers.tex
  run_robustness.py            bateria de robustez (dispositivo errado, tipo hardware, pares correlacionados, deriva)
  run_sequence_revision.py     SeQUeNCe: sementes extras e variantes robustas     [Python ≥ 3.12]
  run_compensation.py          compensação unitária antes da destilação (κ coerente vs PMD)
  fisher_joint.py              informação de Fisher conjunta (estado do enlace × dispositivo)
  drift_mapping.py             escala da deriva nas coordenadas do filtro e em tempo físico
  run_sequence_rev2.py         SeQUeNCe com o código atual, 6 sementes em tudo  [Python ≥ 3.12]
  make_rev2.py                 números e tabelas da 2ª revisão (numbers_rev2.tex)
  run_realistic.py             regime PMD realista (p = 0,0075) e robustez nele
  run_regime_map.py            mapa de regimes p × F* (sementes 300–305)
  run_narrowband.py            estudo de caso: memória de banda estreita (sementes 400–411)
  run_confirm.py               confirmação pré-especificada: main / robust / stack (sementes 200–211)
  make_rev4.py                 números, tabelas e fig_map da 4ª rodada (numbers_rev4.tex)
  tune_deploy.py               ajuste do ACED-deploy e do depth rule nas sementes 0–5 (deploy_tuning.json)
  run_confirm_extra.py         R=0/R=1, depth rule com todos os frames e composição da certificação (rodada 5)
hardware/
  run_ibm_hardware.py          96 circuitos de herald + 4 de calibração Bell (token só via conta salva/env)
  analyze_ibm_hardware.py      teste da Prop. 2 por padrão de Pauli, colapso, β por frame, estimação,
                               teste com metades independentes dos tiros
  compare_runs.py              compara execuções (dias, com/sem twirling) e resume os controles sem rodada
paper/          main.tex (texto principal), supplement.tex (Material Suplementar), ANALYSIS_PLAN.md,
                refs.bib, figures/, tabelas e macros gerados
tests/          testes (matriz densidade, cruzamento com o SeQUeNCe, provas numéricas da teoria)
results/        JSONs de todos os experimentos
figures/        PNGs
reports/        aced_report.html
```

## Uso rápido

```python
import numpy as np
from aced.bell import LocalNoise
from aced.link import SCENARIOS
from aced.policies import Policy, PolicyConfig
from aced.sim import simulate

noise = LocalNoise(p1=1e-3, p2=1e-2, pm=1e-2)           # ruído local calibrado do nó
q_true = SCENARIOS["jumps"].generate(seed=0)            # (T, 4) estados Bell-diagonais do link
rng = np.random.default_rng(0)
aced = Policy(PolicyConfig("ACED", "adaptive", use_heralds=True, planner="chance",
                           device_range=2.5),            # None = confia no ruído calibrado
              noise, F_target=0.95, rng=rng)
rec = simulate(aced, q_true, noise, F_target=0.95, N=256, rng=rng)
print(rec["goodput"].mean(), rec["violation"].mean())
```

Para integrar num controlador real, use a interface da política diretamente:
`plan = policy.plan(t)` → roda `plan.action.frames` (profundidade = número de frames) nos pares da época →
`policy.observe({"action": plan.action, "heralds": [(n_r, s_r), ...], "probes": [], "tomo": {}})`.

## Modelo do dispositivo

`LocalNoise` cobre: despolarização de 1 e 2 qubits (`p1`, `p2`), leitura (`pm`), falha global do registrador no
estilo SeQUeNCe (`pglob = 1 − gA·gB`), envelhecimento das entradas por nível (`idle_levels`, a partir do tempo de
armazenamento e de T/perfil de erro da memória via `memory_idle_channel`) e espera final antes da entrega
(`final_idle`). Com `PolicyConfig(extra={"memory_model": (T, (ex, ey, ez))})` a política atualiza esse termo a partir
dos tempos de armazenamento observados.

## Reproduzir

```bash
pip install numpy scipy matplotlib qiskit qiskit-aer qiskit-ibm-runtime pytest
pytest tests/
python scripts/run_fake_ibm.py                     # hardware real: IBM_BACKEND=ibm_xxx QISKIT_IBM_TOKEN=... (só via env)
python scripts/run_benchmark.py all --seeds 8      # ~45 min em 2 núcleos
# validação no SeQUeNCe (requer Python ≥ 3.12 e SeQUeNCe 1.2.0, disponível no PyPI como "sequence")
uv venv --python 3.12 venv312 && source venv312/bin/activate
uv pip install "sequence==1.2.0" numpy scipy matplotlib qiskit qiskit-aer pytest
python scripts/run_sequence_validation.py all --seeds 3 --epochs 100
python scripts/run_physics_stress.py
python scripts/make_validation_report.py
python scripts/run_ft_analysis.py
python scripts/make_report.py
```

## Artigo (reprodução completa)

Versões usadas: Python 3.11 (3.12 para o SeQUeNCe) e os pacotes de `requirements-lock.txt`; os fluxos
aleatórios do NumPy podem mudar entre versões. `MANIFEST.sha256` lista os hashes de código e resultados.


```bash
python scripts/run_paper_benchmark.py main,sensitivity,budget --seeds 12 --procs 2   # ~2 h em 2 núcleos
PYTHONPATH=. python scripts/run_sequence_paper.py                                   # venv 3.12, ~1–2 h
python hardware/run_ibm_hardware.py --backend ibm_torino --shots 4096               # no SEU computador
python hardware/analyze_ibm_hardware.py results/ibm_hw_<backend>_<data>.json
python scripts/run_robustness.py && python scripts/run_robustness.py extra
python scripts/run_physics_stress.py closed_ext
PYTHONPATH=. python scripts/run_sequence_revision.py ba                             # venv 3.12
# 2ª revisão
python scripts/run_compensation.py tune && python scripts/run_compensation.py
python scripts/fisher_joint.py && python scripts/drift_mapping.py
python scripts/run_robustness.py rev2
python scripts/run_paper_benchmark.py main --policies "ACED: risk-neutral, M=512;ACED: risk-neutral, R>=1;ACED: Thompson sampling;EKF + chance planner (step 0.05);ACED: one-epoch planning delay"
python scripts/run_paper_benchmark.py main --seed0 100 --tag _holdout --policies "..."      # sementes nunca usadas
python scripts/run_paper_benchmark.py main --target 0.93 --tag _target0.93 --policies "..."  # e 0.97
python scripts/run_frontier.py                                                       # fronteira risco × goodput
PYTHONPATH=. python scripts/run_sequence_rev2.py abc                                 # venv 3.12
python scripts/make_paper_figures.py theory,main,calib,budget,sens,physics,ft,frames3,seq,hw,variants,robust,damping,tex
python scripts/make_rev2.py
# robustez: a tabela completa vem de vários subcomandos que se fundem em results/robustness.json
python scripts/run_robustness.py && for m in extra rev2 fill keptcal cert rev3; do python scripts/run_robustness.py $m; done
python scripts/run_realistic.py ab && python scripts/run_realistic.py c        # regime de anisotropia fraca
# 4ª rodada (configuração congelada em paper/ANALYSIS_PLAN.md antes de rodar)
python scripts/tune_deploy.py                                                   # sementes de desenvolvimento 0–5
python scripts/run_confirm.py main && python scripts/run_confirm.py robust && python scripts/run_confirm.py stack
python scripts/run_regime_map.py && python scripts/run_regime_map.py "Raw (R=0)"
# 5ª rodada (desvios declarados)
python scripts/run_confirm_extra.py fixed,drtune,drall,certdiag
python scripts/run_narrowband.py
python scripts/make_rev4.py
# 7ª rodada: deriva de polarização medida (Kucera et al. 2024; Zenodo 13369496, CC-BY 4.0; ver data/real/README.md)
python scripts/run_measured_drift.py       # ~25 min em 2 núcleos; constrói data/real/kucera_*.npz a partir dos zips
python scripts/make_measured.py            # figura fig_drift, tabela table_md e macros numbers_rev7.tex
# o principal e o suplemento se referenciam (pacote xr): compilar os dois duas vezes
cd paper && for i in 1 2; do pdflatex supplement; bibtex supplement; pdflatex main; bibtex main; done; pdflatex supplement; pdflatex main
```

## Controles de hardware pedidos na revisão (rodar no SEU computador)

```bash
# mesmo layout da execução de 23/09 no ibm_fez; com controles sem rodada
python hardware/run_ibm_hardware.py --backend ibm_fez --shots 4096 --controls --layout 123,142,136,143
# o mesmo sem twirling
python hardware/run_ibm_hardware.py --backend ibm_fez --shots 4096 --controls --layout 123,142,136,143 --no-twirling
# repetir o primeiro comando em outro dia; depois
python hardware/compare_runs.py results/ibm_hw_ibm_fez_*.json
```

## Versão em português

O texto traduzido está em `paper/pt/*.tex` (glossário em `paper/pt/GLOSSARIO.md`).
Números, tabelas e figuras são gerados a partir da versão em inglês.

```bash
python scripts/make_pt.py          # numbers*_pt.tex, table_*_pt.tex, main_pt.tex, supplement_pt.tex
bash scripts/run_pt_figs.sh        # figuras em paper/figures_pt/ (as figuras em inglês não são alteradas)
cd paper && for i in 1 2; do pdflatex supplement_pt; bibtex supplement_pt; pdflatex main_pt; bibtex main_pt; done; pdflatex supplement_pt; pdflatex main_pt
```

É preciso o pacote babel em português (`texlive-lang-portuguese`).
