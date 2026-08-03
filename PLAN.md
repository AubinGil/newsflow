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

**Exit met:** the demo endpoint uses the exact Nemotron projection index and frozen
reranker with service-aware fallbacks. The preregistered 50-query result and generated
query manifest are recorded in `RESULTS.md` and `runs/`.

## Phase 3 — Document understanding: NER + duplicate detection — **built**

- NER: first pass shipped (GLiNER mention detection). Checkpoint comparison and the
  metric fix are planned in detail in **[PLAN_NER.md](PLAN_NER.md)**
- NER: spaCy trf or GLiNER; score against MIND's own Wikidata annotations (free labels)
- Near-dup detection: MinHash-LSH candidates (datasketch) → embedding-cosine confirm →
  story clusters ("same event, 12 outlets")
- Wire into recs: collapse duplicate stories in recommendation output

**Exit:** cluster spot-check notebook + dedup-aware rec lists.

Implemented: MinHash-LSH candidates, normalized embedding confirmation, deterministic
story IDs, dedup-aware live recommendation lists, cluster APIs and the wire-desk UI.

## Phase 4 — Live ingestion — **operational**

- ~10 RSS feeds (CBC, Reuters, AP, BBC…) → feedparser + trafilatura extraction
- New articles: embed → NER → dedup-assign → instantly recommendable via B2 (no retrain)
- Windows scheduled task every 30 min
- Stretch (Books nod): PDF/OCR ingestion path into the same pipeline

**The ranking gate, answered before writing any ingestion code.** "Instantly
recommendable, no retrain" was only half true. The content tower does score unseen
article text without retraining, but the 24-hour prior that supplies most of this
system's retrieval quality counts *clicks* out of MIND's behaviour log, and a live
article has none. A recency prior — same shape, same normalization, keyed on first
appearance instead of click count — was measured against it on the held-out test
partition: **Recall@10 0.03669 vs 0.01990, nDCG@10 0.01790 vs 0.00891**, for a 0.2%
cost in impression AUC. The signal live news can supply is the better of the two, so
ingestion is unblocked. Full protocol and caveats in RESULTS.md.

Implemented in `src/ingest/rss.py` and `src/serve/app.py`:

- RSS summaries are parsed and cleaned without crawling publisher pages.
- Canonical-URL identities and stable item IDs live above the frozen vocabulary in an
  atomic sidecar catalog and embedding matrix.
- Encoder availability: the selected Nemotron encoder needs the local embed service on
  `:8093`. BGE runs in-process but is not the selected encoder.
- Serving projects new vectors through the trained content tower and applies
  `0.8 * neural + 0.2 * recency`.
- `scripts/install_ingest_task.ps1` installs the 30-minute Windows refresh task.
- The server hot-reloads a changed, internally consistent sidecar and retains its last
  valid snapshot during the catalog/embedding replacement window.
- A 48-hour `first_seen` retention window bounds the live catalog. The 2026-08-03
  end-to-end smoke run fetched 363 stories from all 10 configured sources and added the
  38 it had not already seen, leaving a 400-item live catalog; its machine-readable
  report is `runs/live-ingest-smoke.json`.
- Nothing ingested can be scored against ground truth, so Phase 4 cannot be *measured*
  the way every other phase here is. The gate above is the substitute, and it is the
  reason it was run first.
- Terms of use: full-text extraction from wire services is a licensing question, not
  just a technical one. RSS summaries are the safer default for a public repository.

**Exit:** yesterday's real news searchable + recommendable.

The exit is met for embedding, search, recommendation, retention and scheduled refresh.
Duplicate assignment is integrated. Live entity inference remains optional because the
selected GLiNER service is not an operational dependency of the scheduled RSS job.

## Phase 5 — Serving + demo UI — **partly done**

Built: `/api/feed`, `/api/search`, `/api/bootstrap`, `/api/health` and the static HTML
frontend (no build step), with "because you read X" explanations taken from nearest
history item rather than attention weights. Launch is one command, `Start Newsflow.bat`.

**FastAPI was dropped.** Nothing here needs async, validation, dependency injection or
OpenAPI, and the standard library's `ThreadingHTTPServer` removes a dependency from a
demo whose whole point is that a reviewer can run it. Recorded as a decision, not an
omission — the same reasoning as the pure-stdlib edge agent elsewhere.

`/api/similar/{item}`, `/api/clusters/today` and the cluster view landed once phase 3
duplicate detection existed, and the wire-desk panel reads the cluster endpoint
directly. Entity-based explanations are still not built: the "because you read X" line
comes from nearest-history similarity, not from shared entities.

**Exit:** met. Entity-based explanations remain the one deliberate omission.

---

## Interview talking points to bank along the way

- Sampled-negatives vs full-catalog eval inflation (why published HR@10 numbers mislead)
- Why ID-based SASRec collapses on news (item churn / cold start) and what fixes it
- Why popularity+recency is brutally strong in news, and what beats it
- Dedup across outlets as candidate-gen + confirm (MinHash → embeddings)
