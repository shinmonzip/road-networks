# Road Networks — RoadNet-TX Analysis

Este repositório contém a análise da rede de estradas do Texas (SNAP: `roadNet-TX`).

Conteúdo principal:
- `roadnet_tx_analysis.py` — script para processar o arquivo SNAP e gerar métricas/CSVs.
- `roadnet_tx_analysis.ipynb` — notebook com metodologia, gráficos e discussão (pronto para apresentação).
- `outputs/roadnet_tx/` — CSVs e resumo gerado (`degree_histogram`, `degree_loglog`, `summary`).

Observações importantes:
- O arquivo de dados bruto `roadNet-TX.txt` é grande (~56 MB). Ele está mantido localmente, mas removido do index Git para evitar problemas no GitHub.

Instruções rápidas (Linux/macOS):
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# Gerar os outputs (se precisar reprojetar):
python3 roadnet_tx_analysis.py --input roadNet-TX.txt --outdir outputs/roadnet_tx
```

Para visualizar o notebook:
```bash
jupyter lab roadnet_tx_analysis.ipynb
```

Referências:
- SNAP: https://snap.stanford.edu/data/roadNet-TX.html
- algs4-py: https://github.com/shellfly/algs4-py
