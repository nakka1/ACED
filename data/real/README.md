# Dados reais usados no artigo

## Deriva de polarização medida (Kucera et al., npj Quantum Inf. 10, 88 (2024))

- Fonte: Zenodo, doi:10.5281/zenodo.13369496 (C. Haen, Saarland University), licença CC-BY 4.0.
- Arquivos: `PolarizationDrift.zip` (30,7 MB) e `PolarizationDriftAfterStab.zip` (5,6 MB).

### Reprodução a partir dos dados brutos

Baixe os dois zips e extraia aqui, de modo que existam:
- `data/real/PolarizationDrift/PolarizationDrift/Drift_09022023/`
- `data/real/PolarizationDrift/PolarizationDrift/Drift_10022023/`

Depois, apague `kucera_clean.npz` e `kucera_epochs.npz` e rode `scripts/run_measured_drift.py`.

### Arquivos derivados

- `kucera_clean.npz` (não incluído no pacote, por tamanho; é recriado a partir dos zips):
  - tempo em s desde 09/02/2023 00:00, hora local;
  - rotação SO(3) da fibra em relação à primeira amostra;
  - potências;
  - amostras com falha do comutador removidas.
- `kucera_epochs.npz` (incluído): épocas de 60 s, com a rotação da primeira amostra e a rotação média de cada época, nos eixos de Pauli.

O carregamento e a limpeza estão em `scripts/real_kucera_load.py`. A validação contra a coluna de fidelidade de processo dos arquivos originais deu correlação 0,99.

## Desfasamento de memória

Calibrado com N_1/e = 1,33e5 tentativas (Bradley et al., npj Quantum Inf. 8, 122 (2022)), um valor tirado do texto do artigo. Nenhum arquivo de dados foi usado.
