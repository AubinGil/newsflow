# Newsflow — Project Plan

**Goal:** end-to-end news understanding + personalization system mirroring the Apple
News/Books/Stocks ML stack: text extraction → NER → duplicate detection → search →
recommendation → serving.

Target role: Apple Senior MLE, News/Books/Stocks team, Toronto (LinkedIn job 4444517995).
Job-description keywords covered: text extraction, named entity recognition, duplicate
detection, search, ranking, recommendations, end-to-end user-facing ML features.

---

## Phase 1 — Sequential recommender on MIND (core; do first)

Data: MIND-small (50K users, ~65K articles) from msnews.github.io.
- `news.tsv` — article ID, category, title, abstract, Wikidata entities
- `behaviors.tsv` — impression logs: time-ordered click history + impression list with labels

Prep (`src/data/`):
1. `download_mind.py` — fetch + unzip MIND-small train/dev
2. `prepare.py` — per-user chronological click sequences; item vocab; report the key
   stat: **fraction of dev articles never seen in training** (cold-start churn)
3. `embed_articles.py` — precompute title+abstract embeddings (bge-small-en-v1.5),
   save `.npz` keyed by article ID

Models (`src/models/sasrec.py`), shared backbone:
- **B0** popularity/recency baseline (clicks in last N hours) — must beat this
- **B1** SASRec-ID: learned ID embeddings + positional → 2 causal attention blocks →
  dot-product scoring; sampled-softmax next-item loss
- **B2** SASRec-Content: same backbone, item embeddings = frozen text embeddings through
  a trainable projection MLP → scores unseen articles with zero retraining
- **B3** (optional) hybrid ID+content — usually wins; nice ablation

Eval (`src/eval/`) — BOTH protocols, explain the gap:
- MIND-standard impression ranking: AUC, MRR, nDCG@5/10 (NRMS ref ≈ 0.678 AUC on small-dev)
- Full-catalog ranking: recall@10 / nDCG@10 (honest retrieval setting; much lower)

**Exit:** README results table B0/B1/B2(/B3) × both protocols + written cold-start finding.

## Phase 2 — Search: embed → retrieve → rerank

- FAISS (or LanceDB) index over Phase-1 article embeddings
- Bi-encoder top-100 → cross-encoder rerank (bge-reranker-base) → top-10
- ~50-query eval set from article titles (LLM paraphrase); recall@10/MRR before vs after rerank

**Exit:** `search.py` CLI/endpoint + rerank-lift table.

## Phase 3 — Document understanding: NER + duplicate detection

- NER: first pass shipped (GLiNER mention detection). Checkpoint comparison and the
  metric fix are planned in detail in **[PLAN_NER.md](PLAN_NER.md)**
- NER: spaCy trf or GLiNER; score against MIND's own Wikidata annotations (free labels)
- Near-dup detection: MinHash-LSH candidates (datasketch) → embedding-cosine confirm →
  story clusters ("same event, 12 outlets")
- Wire into recs: collapse duplicate stories in recommendation output

**Exit:** cluster spot-check notebook + dedup-aware rec lists.

## Phase 4 — Live ingestion

- ~10 RSS feeds (CBC, Reuters, AP, BBC…) → feedparser + trafilatura extraction
- New articles: embed → NER → dedup-assign → instantly recommendable via B2 (no retrain)
- Windows scheduled task every 30 min
- Stretch (Books nod): PDF/OCR ingestion path into the same pipeline

**Exit:** yesterday's real news searchable + recommendable.

## Phase 5 — Serving + demo UI — **partly done**

Built: `/api/feed`, `/api/search`, `/api/bootstrap`, `/api/health` and the static HTML
frontend (no build step), with "because you read X" explanations taken from nearest
history item rather than attention weights. Launch is one command, `Start Newsflow.bat`.

**FastAPI was dropped.** Nothing here needs async, validation, dependency injection or
OpenAPI, and the standard library's `ThreadingHTTPServer` removes a dependency from a
demo whose whole point is that a reviewer can run it. Recorded as a decision, not an
omission — the same reasoning as the pure-stdlib edge agent elsewhere.

Not built: `/similar/{article}`, `/clusters/today` and the cluster view, all of which
depend on phase 3 duplicate detection. Entity-based explanations likewise wait on NER
arm selection (PLAN_NER.md).

**Exit:** met for the feed and search paths; cluster view outstanding.

---

## Interview talking points to bank along the way

- Sampled-negatives vs full-catalog eval inflation (why published HR@10 numbers mislead)
- Why ID-based SASRec collapses on news (item churn / cold start) and what fixes it
- Why popularity+recency is brutally strong in news, and what beats it
- Dedup across outlets as candidate-gen + confirm (MinHash → embeddings)
