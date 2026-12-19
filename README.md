# Newsflow

A news personalization engine built on the [MIND dataset](https://msnews.github.io/)
(Microsoft News Dataset), with a from-scratch PyTorch SASRec comparing content-based
sequential recommendation against a popularity baseline under news-scale item churn.

## Windows desktop reader

The [Flutter app](app/README.md) is a lightweight, intelligent recommendation engine that runs locally. It brings together live RSS feeds, on-device SASRec ranking, on-device semantic search with EmbeddingGemma 2, topic following, bookmarks and keyword-based deals. See the linked guide for the local data and model exports required before building. The phone targets remain untested.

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
| Mention detection (NER) | Built, four arms compared on 1,000 MIND articles |
| Local demo server and UI | Built, serves the trained checkpoint (see below) |
| Duplicate detection | Built (MinHash candidates + embedding confirmation) |
| Recency vs click-popularity prior | Built, measured (the Phase 4 ranking gate) |
| Live RSS ingestion | Operational, including duplicate assignment |
| Cluster view, `/similar` endpoint | Built |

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
prepared catalog, then opens `http://127.0.0.1:8765`. Port 8080 remains available for
HAPI FHIR. It needs the setup and data
pipeline below to have run first. [DEMO.md](DEMO.md) covers the launcher options.

The feed is the measured system: the Nemotron content dual tower fused with the 24-hour
popularity prior at the frozen 0.10 weight, with each story traced back to the item in
that reader's history it sits closest to. The five reading profiles are mined from real
MIND dev users — one distinct user per profile, and only where that user's clicks are
dominated by the profile's categories.

The server is a **standard-library `ThreadingHTTPServer`**,
not FastAPI or any framework — one process, CPU, localhost, and no account system.
Feedback remains device-local. The Systems view can submit the single fixed
`newsflow_live_refresh` Airflow DAG, which fetches RSS, embeds through the JetBot,
clusters duplicate coverage, hot-reloads the catalog, and verifies the result. The
bridge cannot accept container names, commands, or shell arguments from the browser.
The search box uses exact FAISS retrieval over the trained Nemotron projection, then
the frozen 0.8-weight reranker when its service is available. It falls back to semantic
retrieval and finally lexical matching if a local service is offline. The signal number
beside each story ranks it against the others in
that edition and is not a probability.

That search path is benchmarked in [RESULTS.md](RESULTS.md) against the preregistered
protocol in [SEARCH_BENCHMARK.md](SEARCH_BENCHMARK.md), and the headline figures are
low on purpose: **Recall@10 0.20 for the reranked arm.** The protocol judges the single
source article as the only relevant result, so genuinely relevant coverage of the same
story scores as a miss. Every arm pays that penalty equally, which keeps the comparison
between them fair while making the absolute numbers a floor rather than an estimate of
retrieval quality.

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

## Live ingestion

With the Nemotron service running on port 8093, ingest the default feeds and restart
the demo:

```powershell
python -m src.ingest.rss
# Optional: install the 30-minute Windows task (run once).
.\scripts\install_ingest_task.ps1
```

Repeat `--feed URL` for a custom feed list. The idempotent job stores RSS-provided
summaries (not publisher page text), assigns IDs above the frozen MIND vocabulary, and
atomically updates `data/live`. Live candidates use 80% neural score and 20% first-seen
recency; historical candidates retain the measured 90% neural / 10% click-popularity blend.
The server notices new atomic sidecars on the next request without a restart, and ingestion
keeps a rolling 48-hour catalog. The recorded live smoke run fetched 363 stories from all 10
configured sources and added the 38 it had not already seen — the job is idempotent, so a
re-run over an already-populated catalog fetches everything and stores only what is new —
leaving 400 live items served through both feed and search.
`runs/live-ingest-smoke.json` is that run's report.

## Tests

```powershell
.\.venv\Scripts\python -m pytest tests -q
```

63 tests across ten files, all offline in under two seconds, needing neither the
dataset nor a model service. They cover MIND preparation (`test_prepare.py`, a golden
fixture asserting history de-duplication, timestamp tie-breaking and cold-start
counting), NER span scoring on both denominators, the leave-one-out gazetteer, typed
regex extraction, popularity/recency blending, RSS ingestion identity and retention,
story clustering, and the serving layer — including static-path traversal (`/../` and
`%2e%2e`), profile-slot tie rejection, relevance spread on degenerate input, and the
CPU entry point's padding trim and non-finite clamp.

These are fixture tests. No test loads trained weights — the one that builds a `SASRec`
does so with random initialization to exercise the CPU entry point — so a passing suite
is not evidence that the measured numbers reproduce. `runs/` is what backs those.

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

Four arms, one sample of 1,000 articles, one threshold, one scorer. Recall is identical
on both denominators by construction, so it is listed once.

| Arm | Predictions | Exact R | Overlap R | Exact P (restricted) |
|---|---:|---:|---:|---:|
| `nvidia/gliner-PII` (was the incumbent) | 5,107 | 0.7282 | 0.8294 | **0.5603** |
| `urchade/gliner_multi-v2.1` (**selected**) | 7,203 | 0.7632 | 0.8879 | 0.4284 |
| spaCy `en_core_web_trf` | 7,159 | 0.7437 | 0.9143 | 0.4002 |
| train-only gazetteer | 12,126 | **0.8125** | **0.9260** | 0.2665 |

Two denominators are reported because MIND annotates Wikidata-*linked* entities only:
a correctly detected mention its linker could not resolve scores as a false positive,
and 505 of the 2,000 scored fields carry no reference at all. `restricted` drops those
fields, which isolates precision. Full reasoning is in RESULTS.md.

**The recall ranking is the reverse of the precision ranking, and both track how many
spans an arm emits** — the gazetteer wins recall by guessing 3.5 references' worth of
spans. Recall leads here because precision is bounded above by the linker, but recall
only means something against a fixed prediction budget, and these arms do not share
one. The two model arms happen to land within 0.6% of each other on volume, and there
they tie: GLiNER wins exact recall, spaCy wins boundary-tolerant recall.

The most conservative arm, the PII checkpoint, posts the best exact F1 of all four.
That is the reference rewarding abstention exactly as predicted, not a detector
result — which is the clearest evidence in the project that F1 against MIND's entity
labels is not a detector-quality ranking.

The **train-only gazetteer** is the finding worth reading. Built only from surface
forms in training-catalog articles, with each article's self-supplied forms withheld,
it recovers 83% of exact mention spans on dev-only articles — *more* than on articles
it was built from (0.8313 vs 0.8061). Entities recur even where articles do not, so
the 46.29% item cold-start figure does not carry over to the entity layer.

```powershell
pip install gliner
python src\nlp\extract_entities.py --local-model urchade/gliner_multi-v2.1 --limit 1000 `
  --device cuda --output data\processed\articles_ner_gliner_multi_1000.parquet `
  --report runs\gliner-multi-ner-1000.json

python -m spacy download en_core_web_trf
python -m src.nlp.extract_entities_spacy       # supervised baseline
python -m src.nlp.extract_entities_gazetteer   # train-only gazetteer, leave-one-out
python -m src.nlp.typed_regex                  # dates/money/scores/tickers, separate table
```

To reproduce the original row instead, `src/nlp/gliner_service.py` is a
standard-library reimplementation of the HTTP contract the first run used
(`/health` + `/redact`); start it and omit `--local-model`. Both backends normalize
entities identically, so for a fixed checkpoint they are interchangeable and a
backend change cannot be mistaken for a model change.

```powershell
python src\nlp\gliner_service.py --model urchade/gliner_multi-v2.1 --port 8071
```
