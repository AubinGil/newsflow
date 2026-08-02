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
| Local demo server and UI | Built, serves the trained checkpoint (see below) |
| Duplicate detection | **Not built** (PLAN phase 3) |
| Live RSS ingestion | **Not built** (PLAN phase 4) |
| Cluster view, `/similar` endpoint | **Not built** (PLAN phase 5) |

[RESULTS.md](RESULTS.md) is the complete experimental record, including the
negative results.

## Repository contents

Source and metric reports only. The MIND dataset, derived embeddings, FAISS indexes
and trained weights are gitignored: MIND is redistributed under Microsoft's terms, so
fetch it with `src/data/download_mind.py` rather than cloning it. The JSON files under
`runs/` are committed so every number quoted in RESULTS.md can be checked against the
run that produced it. `HF_TOKEN` is read from the environment and never committed.

## Local demo

![The Newsflow feed: a lead story with its explanation, the reader's recent history, and
how the edition was scored](docs/screenshots/feed.jpg)

`Start Newsflow.bat` (or `.\scripts\newsflow.ps1`) loads the trained checkpoint and the
prepared catalog, then opens `http://127.0.0.1:8080`. It needs the setup and data
pipeline below to have run first. [DEMO.md](DEMO.md) covers the launcher options.

The feed is the measured system: the same content dual tower fused with the 24-hour
popularity prior at the frozen 0.10 weight, with each story traced back to the item in
that reader's history it sits closest to. The five reading profiles are mined from real
MIND dev users — one distinct user per profile, and only where that user's clicks are
dominated by the profile's categories.

Two things it is **not**. The server is a **standard-library `ThreadingHTTPServer`**,
not FastAPI or any framework — one process, CPU, localhost, no auth and no persistence.
And the **search box is a plain lexical scan** written for the demo, not the FAISS and
Nemotron retrieval path that RESULTS.md measures; do not read search quality as a
retrieval result. The signal number beside each story ranks it against the others in
that edition and is not a probability.

![Recommended stories in a three-column grid, each carrying its own signal number and the
history item it was matched to](docs/screenshots/stories.jpg)

## Setup

```powershell
.\scripts\setup.ps1                                 # create .venv, install deps
.\.venv\Scripts\python src\data\download_mind.py    # fetch MIND-small (~120 MB)
```

MIND is gated on Hugging Face. Accept its terms, create a read token, and set
`$env:HF_TOKEN` before downloading; `download_mind.py` says so if it hits a 403.

## Data pipeline

Everything below assumes these three steps have run in order. `prepare.py` is the
frozen boundary: it fixes the catalog, the 1-based item vocabulary and the
chronological click sequences that every later phase reads.

```powershell
python src\data\prepare.py                  # -> data\processed\*.parquet, item_vocab.json, stats.json
python src\data\embed_articles.py           # -> article_embs.npz          (BGE, local encoder)
python src\data\embed_articles_nemotron.py  # -> article_embs_nemotron3.npz (needs the embed service)
```

`embed_articles.py` runs `BAAI/bge-small-en-v1.5` in-process and needs no service.
`embed_articles_nemotron.py` posts to a local Nemotron embedding service on
`127.0.0.1:8093`; the encoder comparison in RESULTS.md is the difference between
these two files. `mine_reranker_candidates.py` produces the reranker training
candidates and requires a trained retrieval checkpoint, so it belongs after Phase 1.

## Tests

```powershell
.\.venv\Scripts\python -m pytest tests -q
```

The suite covers the two pure components: MIND preparation (`test_prepare.py`,
a golden fixture asserting history de-duplication, timestamp tie-breaking and
cold-start counting) and NER span scoring (`test_extract_entities.py`). Both run
offline in under a second and need neither the dataset nor a model service.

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

`src/nlp/extract_entities.py` annotates title and abstract spans over an HTTP
GLiNER service, writes resumable Parquet checkpoints, and scores mention detection
against MIND's supplied surface forms. Labels, normalized entity names and Wikidata
linking are all outside the reported score.

| Checkpoint | Sample | Denominator | Exact P | Exact R | Exact F1 | Overlap F1 |
|---|---:|---|---:|---:|---:|---:|
| `nvidia/gliner-PII` | 1,000 articles | full | 0.4974 | 0.7282 | 0.5910 | 0.6732 |
| `nvidia/gliner-PII` | 1,000 articles | restricted | 0.5603 | 0.7282 | 0.6333 | 0.7214 |

Two denominators are reported because MIND annotates Wikidata-*linked* entities only:
a correctly detected mention its linker could not resolve scores as a false positive,
and 505 of the 2,000 scored fields carry no reference at all. `restricted` drops those
fields. **Recall is identical under both by construction**, so the restriction isolates
precision — which is why recall leads here and precision is a bounded-above diagnostic.
Full reasoning and the measured effect are in RESULTS.md.

The measured checkpoint is a **PII-specialized** GLiNER model reused with a
twelve-label news schema, because it was the service already running locally.
GLiNER is zero-shot over arbitrary labels, so this runs, but labels such as
`work of art` and `sports team` are off-distribution for it. Even on the restricted
denominator it over-predicts, so this is a starting point rather than a selection;
[PLAN_NER.md](PLAN_NER.md) plans the comparison against a general-purpose checkpoint,
a supervised spaCy baseline and a train-only gazetteer.

Run a checkpoint in-process — no service required:

```powershell
pip install gliner
python src\nlp\extract_entities.py --local-model urchade/gliner_multi-v2.1 --limit 1000 `
  --output data\processed\articles_ner_1000.parquet `
  --report runs\gliner-ner-1000.json
```

To reproduce the original row instead, `src/nlp/gliner_service.py` is a
standard-library reimplementation of the HTTP contract the first run used
(`/health` + `/redact`); start it and omit `--local-model`. Both backends normalize
entities identically, so for a fixed checkpoint they are interchangeable and a
backend change cannot be mistaken for a model change.

```powershell
python src\nlp\gliner_service.py --model urchade/gliner_multi-v2.1 --port 8071
```

