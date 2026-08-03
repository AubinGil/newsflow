# Frozen search benchmark protocol

Frozen before running retrieval on 2026-08-03.

- Catalog: the 65,238 MIND union articles in `articles.parquet`; live RSS items are
  excluded so the target set cannot change during evaluation.
- Query construction: `llama3.2` rewrites the title and abstract as a 5–12 word
  plausible search query. Generated queries are rejected if they share any three-word
  sequence with either source field. The generator, prompt, rejection rule and outputs
  are frozen in `runs/search-benchmark-queries.json` before retrieval is run.
- Sampling: SHA-256 rank of `news_id`; first 25 valid rows are calibration, next 50
  are the one-time evaluation partition.
- Relevance: the source article is the sole judged relevant item. This is strict and
  under-credits other genuinely relevant coverage; all arms share the same limitation.
- Arms: existing lexical scan; exact inner-product retrieval over the frozen trained
  128-dimensional Nemotron content-tower projection;
  Nemotron top-20 followed by `llama-nemotron-rerank-1b-v2`.
- Reranker blend: `0.2 * retrieval_z + 0.8 * reranker_z`, frozen by the earlier
  chronological calibration experiment. It will not be retuned on these queries.
- Metrics: Recall@10, MRR, and median/p95 end-to-end latency. Same catalog, queries,
  target IDs and top-10 cutoff for every arm.
- Failure rule: if either selected local service is unavailable, do not substitute a
  model; report that arm as unavailable and leave the evaluation incomplete.

The initial abstract-token diagnostic was discarded before this protocol was finalized:
it leaked exact indexed abstract text and produced an implausible 0.98 semantic recall.
