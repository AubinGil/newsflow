# Newsflow

End-to-end news understanding + personalization engine: ingestion â†’ NER â†’ duplicate
detection â†’ semantic search â†’ sequential recommendation â†’ serving.

Built on the [MIND dataset](https://msnews.github.io/) (Microsoft News Dataset) with a
from-scratch PyTorch SASRec, comparing ID-based vs content-based sequential
recommendation under news-scale item churn.

See [PLAN.md](PLAN.md) for the full phase plan and [RESULTS.md](RESULTS.md) for the
complete experimental record.

## Setup

```powershell
.\scripts\setup.ps1          # create .venv, install deps
.\.venv\Scripts\python src\data\download_mind.py   # fetch MIND-small (~120 MB)
```

## Phase 1 results

All neural results use the content dual tower (SASRec user tower + frozen BGE article
embeddings with a trainable projection). Metrics are computed over all 73,152 MIND-small
dev impressions. Full-catalog ranking uses the 65,238-article union catalog.

| Model | Training negatives | AUC | MRR | nDCG@5 | nDCG@10 | Full Recall@10 | Full nDCG@10 |
|---|---|---:|---:|---:|---:|---:|---:|
| B0 popularity (24h) | n/a | 0.5355 | 0.2395 | 0.2480 | 0.3125 | 0.003097 | 0.001775 |
| B2 content | random | 0.5413 | 0.2430 | 0.2502 | 0.3163 | 0.000165 | 0.000058 |
| B2 content | impression hard negatives | 0.6378 | 0.2975 | 0.3274 | 0.3913 | 0.001743 | 0.000781 |
| B2 content + 10% 24h popularity | impression hard negatives | **0.6402** | **0.2982** | **0.3284** | **0.3922** | **0.022798** | **0.010787** |

Hard negatives from the actual displayed slate produce a large ranking lift. Late fusion
with a small temporal prior preserves personalized impression ranking while substantially
improving retrieval. The fusion weight was explored on dev and is frozen at 0.10 for future
framework comparisons; it should not be treated as an independently held-out estimate.

### Reproduce

```powershell
python src\models\train_impression.py --variant content --epochs 5 --device cuda
python src\eval\evaluate.py --checkpoint runs\<run>\best.pt --protocol both --device cuda
python src\eval\baseline.py --window-hours 24
python src\eval\evaluate_blend.py --checkpoint runs\<run>\best.pt --alphas .1
```



