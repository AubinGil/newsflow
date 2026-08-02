# Newsflow

A news personalization engine built on the [MIND dataset](https://msnews.github.io/)
(Microsoft News Dataset), with a from-scratch PyTorch SASRec comparing content-based
sequential recommendation against a popularity baseline under news-scale item churn.

## Status

The target pipeline in [PLAN.md](PLAN.md) runs ingestion → NER → duplicate detection →
search → recommendation → serving. What is **built and measured** so far is the
retrieval, ranking and evaluation half:

| Area | Status |
|---|---|
| Sequential recommendation (SASRec two-tower) | Built, evaluated |
| Negative sampling and popularity fusion | Built, evaluated |
| FAISS vector index (exact vs HNSW) | Built, benchmarked |
| Encoder comparison (BGE vs Nemotron) | Built, benchmarked |
| Cross-encoder reranking | Built, four configurations, three rejected |
| GLiNER mention detection | Built, evaluated on 1,000 MIND articles |
| Duplicate detection | **Not built** (PLAN phase 3) |
| Live RSS ingestion | **Not built** (PLAN phase 4) |
| FastAPI serving and demo UI | **Not built** (PLAN phase 5) |

[RESULTS.md](RESULTS.md) is the complete experimental record, including the
negative results.

## Repository contents

Source and metric reports only. The MIND dataset, derived embeddings, FAISS indexes
and trained weights are gitignored: MIND is redistributed under Microsoft's terms, so
fetch it with `src/data/download_mind.py` rather than cloning it. The JSON files under
`runs/` are committed so every number quoted in RESULTS.md can be checked against the
run that produced it. `HF_TOKEN` is read from the environment and never committed.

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

## NER results

Newsflow reuses a loopback `nvidia/gliner-PII` service with a news-specific label
set. `src/nlp/extract_entities.py` annotates title and abstract spans, writes resumable
Parquet checkpoints, and evaluates mention detection against MIND's supplied surface
forms. Wikidata linking is explicitly outside the reported score.

| Sample | Exact precision | Exact recall | Exact F1 | Overlap F1 |
|---:|---:|---:|---:|---:|
| 1,000 articles | 0.4974 | 0.7282 | 0.5910 | 0.6732 |

```powershell
# Start a compatible GLiNER service on 127.0.0.1:8071, then:
python src\nlp\extract_entities.py --limit 1000 `
  --report runs\gliner-ner-1000.json
```


