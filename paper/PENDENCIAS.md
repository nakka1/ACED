# Pendências do rascunho (marcadas em vermelho no PDF com `\todo{}`)

1. **Feito (rodada 6)**: autor, afiliações, agradecimento à IBM Quantum, declaração de uso de IA, "pré-registro" → "plano de análise pré-especificado" (`ANALYSIS_PLAN.md`, versões congeladas em `frozen_code/`), carta de apresentação para a PRA (`submission/`).
   **Ainda com o autor:** financiamento (se houver), URL/DOI do repositório.
   Depositar `ANALYSIS_PLAN.md` + `MANIFEST.sha256` + código/resultados no OSF ou Zenodo (DOI com carimbo de data) e citar no artigo.
   Alvo recomendado: PRA ou Quantum (npj QI exigiria outro formato).
2. **Declaração de uso de IA** conforme a política da revista (código, análise e redação).
3. **Controles de hardware (rodar no seu computador; ver README, seção "Controles de hardware")**:
   - circuitos sem rodada (`--controls`) → separa ruído de preparação/leitura do ruído da rodada;
   - execução sem twirling (`--no-twirling`) → Prop. 2 sob ruído coerente nativo;
   - repetição em outro dia com o mesmo layout (`--layout 123,142,136,143`) → estabilidade de β_f;
   - depois: `python hardware/compare_runs.py results/ibm_hw_ibm_fez_*.json` e reanalisar.
   O texto (Sec. hardware, "four limitations") declara isso como aberto até os dados existirem.
4. **Bibliografia**: `maity2024noise` citado como preprint (versão em periódico não confirmada).
   `zang2023`, `torres2024performance` e `wagner2022pauli` estão no .bib mas não são citados.
   Novas (verificadas na web): antonelli2011sudden, rodimin2025impact, wallman2016noise, huszar2012adaptive,
   wallnofer2020machine, russo2018tutorial, gidney2024inplace (todas citadas).
5. **Feito na 2ª revisão**: compensação unitária (Prop. 1 nova + Tab. comp), PMD como leitura física do enlace,
   Fisher conjunta (não identificabilidade), prior unilateral, tomografia periódica e certificação na Tab. de
   remédios, modelo por frame + calibração local do par guardado, risk-neutral com M=512 e R≥1, Thompson, EKF,
   atraso de uma época, sementes held-out, alvos 0.93/0.97 (R≤4), severidade das violações, goodput absoluto,
   expoente α do tracking com frames ciclados, split de tiros no hardware, Lema 1 no hardware, SeQUeNCe todo com
   o código atual e 6 sementes (inclusive varredura), mapeamento das escalas de deriva.
6. **Feito na 3ª rodada**: bugs da certificação (base aleatória, pm do posterior, trava na abstenção), violação
   entre épocas que entregam e por par, fronteira risco × goodput com híbrido de 3/6/12/27 pares sacrificados
   (sementes held-out), correções de literatura (Disti-Mator, APC, Craddock, Brodsky 2011, Leung–Shor,
   Ruan–Dai–Win, Shi et al.).
7. **Feito (escopo físico, opção a)**: p≈0,09 virou "caso de estresse"; novo regime realista (p=0,0075, DGD ~0,5 ps
   a 1 nm) com alvos 0,95/0,97/0,98 e robustez a 0,97 (`scripts/run_realistic.py`, Sec. "Realistic PMD regime").
8. **Feito na 4ª rodada (opção c)**: artigo reenquadrado (título, resumo, contribuições: identificabilidade +
   mapa de regimes + confirmação pré-especificada + limites) e dividido em `main.tex` (texto principal) e
   `supplement.tex` (Material Suplementar, referências cruzadas via `xr-hyper`; compilar o suplemento e o principal
   duas vezes). Novos: mapa p × F* (sementes 300–305), baseline "depth rule", ACED-deploy congelado em
   `ANALYSIS_PLAN.md` e confirmado em sementes 200–211 com Holm, pilha completa (compensação + calibração +
   heralds + certificação) sob `hardware_frames`, estudo de caso de memória de banda estreita (sementes 400–411),
   bloqueio da certificação, violação condicional agregada (Σ violações / Σ entregas), novas referências verificadas.
   A versão anterior completa está em `main_v3_full.tex` (só para consulta).
9. **Feito na 5ª rodada**: 3ª auditoria (3 revisores) → narrowband corrigido (compensação antes do armazenamento,
   4 cenários, aleatoriedade por cenário), sensibilidade de H2 por semente, R=0/R=1 e melhor esquema fixo na confirmação,
   depth rule com todos os frames (exploratório), TOST, composição da certificação, proposições rebaixadas a lemas,
   literatura (Ruan 2021, Dahlberg, Dehaene, Helsen–Wehner, Proctor, Granade, Ding, Gordon–Kogelnik, Jones, Matsuo,
   Flammia–Liu, Pallister, van den Berg), enquadramento genérico ("anisotropia fraca" em vez de "realista"),
   apêndice FT removido, figuras corrigidas, glossário de variantes, desvios declarados, testes novos, MANIFEST.
10. **Ainda em aberto** (declarado no artigo):
   - ruído que os heralds não veem exige calibração local; erro de 20% nela já quebra o orçamento;
   - pares correlacionados (nenhuma variante mantém o orçamento);
   - decisões dentro da época; compensador com dinâmica própria; ACED em malha fechada no hardware.

Regra: nunca editar `numbers.tex`, `numbers_rev2.tex` nem `table_*.tex` à mão; tudo sai de
`scripts/make_paper_figures.py ...,tex` e `scripts/make_rev2.py`.
