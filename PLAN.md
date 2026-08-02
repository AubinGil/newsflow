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

## Phase 4 — Live ingestion — **gated, gate passed; not built**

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

Remaining work before this phase can run, none of it started:

- `src/ingest/` is still a one-line stub; `feedparser` and `trafilatura` are commented
  out in `requirements.txt`.
- Item identity: `item_vocab.json` is the frozen boundary and the FAISS flat index maps
  row `r` → item `r + 1`. Live articles need IDs outside that vocabulary and an index
  append or rebuild.
- Encoder availability: the selected Nemotron encoder needs the local embed service on
  `:8093`. BGE runs in-process but is not the selected encoder.
- Serving: `src/serve/app.py:296` hardcodes `0.9 * neural + 0.1 * popularity`. A live
  path wants `0.8 * neural + 0.2 * recency`.
- Nothing ingested can be scored against ground truth, so Phase 4 cannot be *measured*
  the way every other phase here is. The gate above is the substitute, and it is the
  reason it was run first.
- Terms of use: full-text extraction from wire services is a licensing question, not
  just a technical one. RSS summaries are the safer default for a public repository.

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
