# NewsFlow Phase 1 Results

## Objective

Build and evaluate a content-aware sequential two-tower news recommender on
MIND-small, with explicit measurement of catalog churn and the gap between
displayed-impression ranking and full-catalog retrieval.

## Data

- 65,238 unique articles across the train/dev union
- 50,000 train users and 50,000 dev users
- 1,112,402 prepared next-item transitions
- 46.29% of unique dev-clicked articles are absent from the training catalog
- Article text: title plus abstract
- Frozen encoder: `BAAI/bge-small-en-v1.5` (384 dimensions)

## Architecture

The user tower is a two-layer SASRec Transformer over the most recent 50 clicked
articles. The item tower projects frozen BGE article vectors into the shared
128-dimensional model space. User-item relevance is a dot product.

The selected training objective uses non-clicked articles from the same MIND
impression as hard negatives. A 24-hour click-popularity prior is fused at
ranking time:

```text
score = 0.90 * standardized_neural_score
      + 0.10 * standardized_log_popularity
```

## Evaluation protocols

### Impression ranking

Ranks only articles that Microsoft displayed in each dev impression.

- AUC: probability that a clicked candidate outranks a non-clicked candidate
- MRR: mean reciprocal rank of clicked candidates
- nDCG@5/10: top-weighted ranking quality with support for multiple clicks

### Full-catalog retrieval

Ranks the clicked candidate against the complete 65,238-article union catalog,
excluding articles already present in the user's history.

- Recall@10: fraction of clicked articles recovered in the first ten results
- nDCG@10: retrieval quality weighted toward the highest ranks

## Full-dev exploratory results

These results use all 73,152 dev impressions. The fusion weight was explored on
this same dev set, so the fused row is an exploratory estimate rather than a
strict held-out result.

| Model | AUC | MRR | nDCG@5 | nDCG@10 | Recall@10 | Full nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| 24h popularity | 0.5355 | 0.2395 | 0.2480 | 0.3125 | 0.003097 | 0.001775 |
| Content, random negatives | 0.5413 | 0.2430 | 0.2502 | 0.3163 | 0.000165 | 0.000058 |
| Content, impression hard negatives | 0.6378 | 0.2975 | 0.3274 | 0.3913 | 0.001743 | 0.000781 |
| Hard negatives + 10% popularity | **0.6402** | **0.2982** | **0.3284** | **0.3922** | **0.022798** | **0.010787** |

## Chronological test partition

Dev impressions are sorted by timestamp. The first 20% form a calibration
partition and the final 80% form the reported test partition (58,522
impressions).

| Model | AUC | MRR | nDCG@5 | nDCG@10 | Recall@10 | Full nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| 24h popularity | 0.5278 | 0.2349 | 0.2431 | 0.3061 | 0.001614 | 0.001001 |
| Impression hard negatives | 0.6343 | 0.2888 | 0.3167 | 0.3817 | 0.001170 | 0.000507 |
| Hard negatives + 10% popularity | **0.6362** | **0.2893** | **0.3175** | **0.3824** | **0.015510** | **0.007120** |
| Impression + in-batch negatives | 0.6113 | 0.2754 | 0.2937 | 0.3559 | 0.000501 | 0.000259 |
| In-batch + 10% popularity | 0.6137 | 0.2778 | 0.2963 | 0.3585 | 0.004563 | 0.002496 |

The earlier impression-hard model and fusion weight were explored before the
chronological partition was introduced. Their partition numbers are useful
comparisons but are not pristine, never-before-seen test estimates. The fixed
five-epoch in-batch run was evaluated without selecting its checkpoint on the
test partition.

## Conclusions

1. Random negatives make sampled validation look healthy but do not teach
   useful full-catalog discrimination.
2. Same-impression hard negatives substantially improve exact MIND ranking.
3. A small freshness/popularity prior is essential for news retrieval and
   provides a large catalog-recall lift without sacrificing personalization.
4. Naive cross-user in-batch positives are harmful negatives in this dataset.
   Even after masking duplicate articles and same-user samples, many articles
   clicked by other users are plausible recommendations, creating false-negative
   pressure.
5. Retain the impression-hard model as the custom PyTorch baseline. Future
   negative mining should use semantically similar non-clicked exposure items,
   not arbitrary other-user positives.

## Selected artifacts

- Model: `runs/content-hard-20260731-134421/best.pt`
- Full-dev evaluation: `runs/content-hard-20260731-134421/evaluation.json`
- Fusion sweep: `runs/content-hard-20260731-134421/evaluation-blend.json`
- Chronological comparison: `runs/content-hard-20260731-134421/evaluation-test.json`
- Mixed-negative negative result:
  `runs/content-hard-20260731-141035/evaluation-test.json`

## Reproduction

```powershell
python src\models\train_impression.py --variant content --epochs 5 --device cuda

python src\eval\evaluate.py `
  --checkpoint runs\content-hard-20260731-134421\best.pt `
  --protocol both --device cuda

python src\eval\evaluate_blend.py `
  --checkpoint runs\content-hard-20260731-134421\best.pt `
  --alphas .1 --window-hours 24 --partition test --device cuda

python src\eval\baseline.py --window-hours 24 --partition test
```

## Model selection decision

The custom PyTorch SASRec remains the selected recommender. Legacy Merlin Models
and Transformers4Rec comparisons are closed as unnecessary: they would not change
the product decision and their dependency constraints make the comparison less
representative than the maintained PyTorch baseline.


## Phase 2: FAISS vector-index benchmark

The selected item tower produces 65,238 vectors of 128 dimensions. FAISS uses
inner product, matching the trained dot-product objective without changing vector norms.
The benchmark uses 5,000 chronological-test user vectors and retrieves top 100.

| Index | efSearch | Exact top-100 overlap | ms/query | Queries/s | Speed vs exact |
|---|---:|---:|---:|---:|---:|
| IndexFlatIP | n/a | **1.0000** | 0.0234 | 42,811 | 1.00x |
| HNSW M=32 | 256 | 0.6766 | 0.0161 | 62,167 | 1.45x |
| HNSW M=32 | 512 | 0.7936 | 0.0377 | 26,497 | 0.62x |
| HNSW M=32 | 1024 | 0.8770 | 0.1023 | 9,777 | 0.23x |
| HNSW M=32 | 2048 | 0.9265 | 0.3307 | 3,024 | 0.07x |

At the current catalog size, exact FAISS is both fast enough and more accurate. HNSW
cannot reach the 0.99 overlap target before becoming substantially slower than exact
search. The selected index is `data/processed/faiss_flat.index`. FAISS row `r` maps to
NewsFlow item ID `r + 1`. HNSW remains useful only when the live catalog grows enough
for exact search latency or memory bandwidth to become material.

Machine-readable reports:

- `runs/faiss-benchmark.json`
- `runs/faiss-benchmark-high-ef.json`

## Phase 2: NVIDIA Merlin compatibility gate

A direct Merlin Models GPU comparison is not technically fair on the selected machine.
The latest Merlin Models release is v23.12.00 (January 2024), its retrieval API is
TensorFlow-first, and the official requirement is TensorFlow `>=2.9,<2.13`. The project
states that its PyTorch API is incomplete. This TensorFlow generation predates RTX 5090
Blackwell support, while the custom baseline uses PyTorch 2.13 + CUDA 13.0.

Docker and NVIDIA GPU passthrough were verified successfully. Merlin Models is therefore
classified as **framework reviewed, runtime benchmark not comparable** rather than being
run on CPU and presented beside a GPU result. No further legacy-framework benchmark is
planned; the custom PyTorch SASRec is retained.

## Phase 3: cross-encoder reranking experiment

A `cross-encoder/ms-marco-MiniLM-L6-v2` reranker was fine-tuned for one epoch on
10,000 MIND clicks and four same-impression negatives per click (50,000 text pairs).
The user text contains the five latest clicked titles; candidate text contains title and
abstract. Evaluation uses the first 5,000 chronological-test impressions, fused dual-tower
top-100 candidates, and cross-encoder top-10 reranking.

| Ranking stage | Recall@10 | nDCG@10 | Added latency/impression |
|---|---:|---:|---:|
| Fused dual tower | **0.03662** | **0.01741** | 0.22 ms retrieval |
| MiniLM cross-encoder rerank | 0.01457 | 0.00632 | 42.70 ms reranking |

Candidate Recall@100 is 0.14419, which is the maximum recall available to the reranker.
The first-pass cross-encoder is rejected: it reduces Recall@10 by 60% and nDCG@10 by
64% while adding substantial latency. The likely issue is distribution shift between
training negatives (articles displayed together) and inference candidates (high-scoring
full-catalog retrieval neighbors). A future reranker must be trained on candidates mined
from the frozen retrieval model, with clicked items injected when absent. Until then, the
fused dual-tower ordering remains selected.

Artifacts:

- `runs/cross-encoder/model/`
- `runs/cross-encoder/evaluation.json`
- `src/models/train_reranker.py`
- `src/eval/evaluate_reranker.py`

## Nemotron embedding comparison

The article encoder was replaced with `nvidia/Nemotron-3-Embed-1B-BF16` while keeping
the SASRec architecture, impression hard negatives, seed, and five-epoch training setup
fixed. The best Nemotron checkpoint is epoch 4.

| Encoder / ranking | AUC | MRR | Impression nDCG@10 | Full Recall@10 | Full nDCG@10 |
|---|---:|---:|---:|---:|---:|
| BGE retrieval | 0.63780 | 0.29750 | 0.39130 | 0.001743 | 0.000781 |
| Nemotron retrieval | **0.64310** | **0.30643** | **0.39894** | **0.002397** | **0.001079** |
| BGE + 24h popularity | 0.64020 | - | 0.39220 | 0.022798 | 0.010787 |
| Nemotron + 24h popularity | **0.64443** | 0.30626 | **0.39829** | **0.028298** | **0.013140** |

Nemotron improves raw full-catalog Recall@10 by 37.5% relative to BGE. With the same
popularity blend, Recall@10 improves by 24.1% and nDCG@10 by 21.8%. Nemotron is the new
selected content encoder. The generic Nemotron relevance reranker is not promoted: user
click history is not an explicit search query, and the earlier MiniLM experiment showed
that an unfitted relevance reranker can substantially damage preference ranking. A future
reranker should be trained on candidates mined from this frozen Nemotron retrieval model.

Artifacts:

- `data/processed/article_embs_nemotron3.npz`
- `runs/content-nemotron3-hard-20260731/best.pt`
- `runs/content-nemotron3-hard-20260731/evaluation.json`
- `runs/content-nemotron3-hard-20260731/blend-alpha010.json`

## Retriever-mined reranker experiment (negative result)

This experiment tested the hypothesis from the MiniLM failure: that the reranker
regressed because its training negatives (articles displayed together) did not
match its inference candidates (high-scoring retrieval neighbors). The fix under
test was mining reranker training data from the frozen retrieval model itself.

Protocol, with all controls applied:

1. `src/data/mine_reranker_candidates.py` ran the frozen Nemotron checkpoint
   (`runs/content-nemotron3-hard-20260731/best.pt`, epoch 4) with the exact
   inference-time scorer (0.9 standardized neural + 0.1 standardized 24h
   log-popularity, history and padding masked) over all 156,332 usable
   MINDsmall_train impressions only. Top-100 candidates were stored with
   retrieval rank and fused score; clicked articles the retriever missed were
   injected with rank -1. Mining is resumable via sharded parquet output.
2. Train-side positive recall@100 is 0.1417, closely matching the 0.157
   candidate recall@100 measured on the test partition, confirming the mined
   negatives match the inference candidate distribution.
3. `src/models/train_reranker_mined.py` fine-tuned the same MiniLM cross-encoder
   recipe as before (1 epoch, seed 42, 4 negatives per positive), but negatives
   were sampled from the mined top-100: 50,000 positives, 250,000 pairs.
4. An ablation trained only on positives the retriever actually placed in its
   top-100 (`--retrieved-positives-only`, 32,459 positives), because 86% of all
   train positives had to be injected, which risks teaching the model that
   clicked articles look unlike retrieval's top candidates.
5. `src/eval/evaluate_reranker.py` gained `--partition` and `--cross-weights`;
   the final score is `(1-w)*standardized retrieval + w*standardized cross`,
   preserving retrieval score as a ranking feature. The weight was swept on the
   calibration partition only; the test partition was touched once for the
   final report.

Calibration sweep (first 5,000 calibration impressions, Recall@10):

| Cross weight | Mined (injected positives) | Mined (retrieved positives only) |
|---:|---:|---:|
| 0.0 (retrieval only) | **0.05346** | **0.05346** |
| 0.1 | 0.05325 | 0.05325 |
| 0.2 | 0.05233 | 0.05174 |
| 0.5 | 0.03702 | 0.03444 |
| 1.0 (pure cross-encoder) | 0.01309 | 0.01627 |

Degradation is monotone in the cross-encoder weight for both variants, so the
calibration-selected weight is 0 and the reranker is rejected. Final test
partition confirmation (first 5,000 chronological-test impressions):

| Ranking | Recall@10 | nDCG@10 |
|---|---:|---:|
| Nemotron fused dual tower | **0.06275** | **0.02901** |
| + mined reranker, w=0.1 | 0.06110 | 0.02798 |
| + mined reranker, w=1.0 | 0.00364 | 0.00193 |
| + retrieved-positives reranker, w=1.0 | 0.00427 | 0.00206 |

Conclusions:

1. Distribution-matched negatives were necessary but not sufficient: the mined
   reranker still cannot add value over the fused dual-tower ordering, even
   blended at low weight, and pure cross-encoder ranking is catastrophic on the
   late (test) partition where freshness dominates.
2. The failure is no longer explainable by negative-sampling mismatch. The
   remaining causes are structural: the cross-encoder reads five history titles
   through a 22M-parameter MiniLM while the retriever uses 1B-parameter
   Nemotron article embeddings and a trained 50-click user tower; the
   cross-encoder has no access to the popularity/recency signal that drives a
   large share of news recall; and displayed-click supervision penalizes
   undisplayed-but-plausible top-100 candidates that are not true negatives.
3. Pure-cross ranking degrades further from calibration (0.013-0.016) to test
   (0.004), consistent with the popularity-blind reranker suffering most where
   catalog churn and freshness matter most.
4. The fused dual-tower ordering remains selected. A future reranker needs
   strictly more information than the retriever, not just pairwise text
   attention: retrieval score plus recency/popularity as explicit features, a
   stronger backbone, or exposure-debiased labels.

Artifacts:

- `data/processed/reranker_candidates_nemotron3/` (+ `meta.json`)
- `runs/cross-encoder-mined/{model,metadata.json,calibration-sweep.json,evaluation.json}`
- `runs/cross-encoder-mined-retrieved/{model,metadata.json,calibration-sweep.json,evaluation.json}`
- `src/data/mine_reranker_candidates.py`
- `src/models/train_reranker_mined.py`

Reproduction:

```powershell
python src\data\mine_reranker_candidates.py
python src\models\train_reranker_mined.py
python src\eval\evaluate_reranker.py `
  --checkpoint runs\content-nemotron3-hard-20260731\best.pt `
  --reranker runs\cross-encoder-mined\model `
  --partition calibration --cross-weights 0 .1 .2 .5 1 --device cuda
```

## Zero-shot Nemotron reranker blend (first positive reranking result)

After the mined-MiniLM negative result isolated backbone capacity and missing
signals as the remaining failure causes, the off-the-shelf
`nvidia/llama-nemotron-rerank-1b-v2` was evaluated zero-shot through its local
vLLM service (WSL, port 8001, `/rerank` API). The query is the user's five most
recent clicked titles joined with "; "; documents are candidate title plus
abstract over the same frozen fused top-100. Service relevance scores span
orders of magnitude, so they are log-transformed before per-impression
standardization. The final score is
`(1-w) * standardized retrieval + w * standardized log cross score`, with `w`
selected on the calibration partition only.

Calibration sweep (first 5,000 calibration impressions):

| Cross weight | Recall@10 | nDCG@10 |
|---:|---:|---:|
| 0.0 (retrieval only) | 0.05346 | 0.02765 |
| 0.2 | 0.05563 | 0.02871 |
| 0.4 | **0.05724** | 0.02846 |
| 0.6 | 0.05488 | 0.02767 |
| 0.8 | 0.04665 | 0.02268 |
| 1.0 (pure rerank) | 0.03870 | 0.01851 |

Selected weight: 0.4. Held-out confirmation (first 5,000 chronological-test
impressions, touched once):

| Ranking | Recall@10 | nDCG@10 |
|---|---:|---:|
| Nemotron fused dual tower | 0.06275 | 0.02901 |
| + zero-shot Nemotron rerank, w=0.4 | **0.06367** | **0.03124** |
| + zero-shot Nemotron rerank, w=1.0 | 0.03988 | 0.01952 |

Conclusions:

1. This is the first reranking configuration in the project that improves the
   fused dual-tower ordering on the held-out test partition: +1.5% Recall@10
   and +7.7% nDCG@10 at w=0.4. It supersedes the earlier untested assumption
   that the generic relevance reranker would not fit click preference data.
2. The capacity hypothesis from the mined-MiniLM post-mortem is supported: a
   1B cross-attention model helps zero-shot where a fine-tuned 22M model hurt.
   The blend structure is essential — pure reranking still loses badly because
   the cross-encoder cannot see the popularity/recency signal carried by the
   retrieval score.
3. Deployment is gated on latency: ~494 ms per impression for 100 candidates
   through the service versus 0.2 ms retrieval. The fused dual tower remains
   the serving default; the w=0.4 blend is the measured quality ceiling.
   Plausible paths to production latency: rerank only the top 20 candidates,
   batch the service API, or distill the 1B reranker into a small model using
   its scores on retriever-mined candidates.

Artifacts:

- `runs/nemotron-rerank-zeroshot-calibration.json`
- `runs/nemotron-rerank-zeroshot-test.json`

Reproduction (service: `start_nemotron_rerank_service.bat`, WSL vLLM):

```powershell
python src\eval\evaluate_reranker.py `
  --checkpoint runs\content-nemotron3-hard-20260731\best.pt `
  --reranker-url http://127.0.0.1:8001/rerank `
  --partition test --cross-weights .4 1 `
  --output runs\nemotron-rerank-zeroshot-test.json
```
### Nemotron candidate-depth optimization

The zero-shot Nemotron reranker was benchmarked on the same first 5,000
chronological-test impressions at top-20, top-30, and top-100 candidate depths.
Top-20 weights were swept on the separate calibration partition; nDCG@10 selected
`w=0.8`, which was then evaluated once on the test partition.

| Candidates | Weight | Recall@10 | nDCG@10 | Rerank latency |
|---:|---:|---:|---:|---:|
| Retrieval only | 0.0 | 0.06275 | 0.02901 | 0 ms |
| 20 | **0.8** | **0.06443** | **0.03465** | **85.59 ms** |
| 30 | 0.4 | 0.06399 | 0.03181 | 138.97 ms |
| 100 | 0.4 | 0.06367 | 0.03124 | 493.58 ms |

The calibrated top-20 reranker improves Recall@10 by 2.68% and nDCG@10 by
19.45% relative to retrieval-only. It is 5.77x faster than top-100 reranking and
also produces better ranking metrics. Top-20 with `w=0.8` is therefore the new
selected quality configuration. At ~86 ms per impression it is suitable for an
optional high-quality serving tier; retrieval-only remains the low-latency path.

Artifacts:

- `runs/nemotron-rerank-top20-calibration.json`
- `runs/nemotron-rerank-top20-selected-test.json`
- `runs/nemotron-rerank-top20-test.json`
- `runs/nemotron-rerank-top30-test.json`

## GLiNER mention detection

The existing loopback `nvidia/gliner-PII` service was reused with twelve
news-oriented labels. One thousand articles, ordered by Newsflow item ID, were
annotated at the model card's recommended threshold of 0.3. Predictions were
scored against MIND title and abstract `SurfaceForms`; labels, normalized entity
names, and Wikidata IDs were not included in the metric.

Scores are reported on two denominators. `full` counts every scored field; `restricted`
counts only fields that carry at least one reference entity. The reasoning is below.

| Matching policy | Denominator | Precision | Recall | F1 |
|---|---|---:|---:|---:|
| Exact character span | full | 0.4974 | 0.7282 | 0.5910 |
| Exact character span | restricted | 0.5603 | 0.7282 | 0.6333 |
| Any character overlap, one-to-one | full | 0.5665 | 0.8294 | 0.6732 |
| Any character overlap, one-to-one | restricted | 0.6382 | 0.8294 | 0.7214 |

GLiNER finds most MIND mentions but overpredicts relative to MIND's sparse entity
annotations. It is accepted as the initial mention detector, with threshold and
label calibration deferred to a separate calibration sample. The component does
not claim entity linking.

### The precision figure is a lower bound, not an error rate

Two properties of the reference make precision here weaker evidence than recall,
and both must be stated before this number is compared against another model.

First, **MIND annotates linked entities, not all entities.** Its `title_entities`
and `abstract_entities` come from an entity linker and carry a `WikidataId`. A
correctly detected mention that the linker could not resolve to Wikidata is absent
from the reference, so it scores as a false positive rather than being out of
scope. Precision is therefore bounded above by the linker's coverage.

Second, **the denominator includes fields with no reference at all.** Only 1,495 of
the 2,000 scored title and abstract fields carry any reference entity, yet
predictions on the other 505 still count against precision. On those fields the
achievable precision is zero regardless of model quality.

The consequence for model selection is the part that matters: scored this way, the
metric rewards *under-prediction*, because a model that abstains on unlinkable
entities scores better than one that finds them. Comparing checkpoints on this
denominator would rank them by how closely they mimic MIND's linker coverage.

**Measured effect.** 574 of the 5,107 predictions — 11.2% — fall on fields with no
reference entity whatsoever, and are false positives by construction. Removing them
moves exact precision from 0.4974 to 0.5603 (+6.29 points) and overlap precision from
0.5665 to 0.6382 (+7.17). **Recall is unchanged at 0.7282 and 0.8294**, and that is
structural rather than a coincidence: a field with no reference contributes nothing to
either the match count or the reference count, so the restriction cannot move recall.
It isolates precision exactly.

Two conclusions follow, and both should be kept:

- The bias is worth correcting. A 6-point precision shift is the same order as the
  margin the ICD-10 study reports as its headline result, so it is not a rounding
  detail, and a checkpoint comparison run on the full denominator alone could be
  swung by it.
- It does not rescue this checkpoint. At 0.5603 exact precision the PII model still
  over-predicts substantially against MIND's annotations. The correct reading is that
  the low precision is *partly* an artifact of the reference and *partly* a real
  property of an off-distribution checkpoint, and the restricted figure separates the
  two rather than excusing either.

Recall is therefore the selection signal for the comparison planned in
[PLAN_NER.md](PLAN_NER.md); precision is reported as a bounded-above diagnostic on
both denominators. The current run is retained as the baseline it is: one checkpoint,
one threshold, one label set, uncalibrated.

Artifacts:

- `src/nlp/extract_entities.py`
- `src/nlp/gliner_service.py` (reference server for the `/health` + `/redact` contract)
- `runs/gliner-ner-1000.json`

## Phase 4 gate: can a live-available prior replace click popularity?

Phase 4 claims new articles are "instantly recommendable, no retrain". Half of that
is structurally true: the content tower embeds article *text*, so it scores an unseen
article without retraining. The other half had no live equivalent. `popularity()`
counts click events out of MIND's `behaviors.tsv`; an RSS article has no clicks, so it
would land at the floor of the prior that supplies most of this system's retrieval
quality. The demo hardcodes that prior at `src/serve/app.py:296`
(`0.9 * neural + 0.1 * popularity`).

This gate was run before any ingestion code, because it is answerable on data already
in the repository and it determines what the live scorer can be.

`recency()` is built as a structural mirror of `popularity()`, so the comparison
isolates the signal rather than the shaping. Popularity is log1p(clicks inside the
trailing window), zero outside it, standardized. Recency is log1p(hours of window
remaining) from an article's **first appearance in the train impression log**, zero
outside it, standardized identically. Same support, same log shape, same
normalization. The two priors correlate at only r = 0.21, so they are genuinely
different signals.

MIND ships no publication timestamp, so first-display is the closest available proxy.
The property that matters for Phase 4 is that it needs a *timestamp* and not a
*click* — an RSS item supplies a pubDate directly.

Weights were swept on the calibration partition only (14,630 impressions), selecting
on full-catalog nDCG@10:

| α | popularity R@10 | popularity nDCG@10 | recency R@10 | recency nDCG@10 |
|---:|---:|---:|---:|---:|
| 0.00 | 0.00450 | 0.00196 | 0.00450 | 0.00196 |
| 0.05 | 0.03939 | 0.02132 | 0.02424 | 0.01184 |
| 0.10 | **0.06190** | **0.03008** | 0.04612 | 0.02759 |
| 0.20 | 0.02865 | 0.01387 | 0.06386 | **0.03637** |
| 0.30 | 0.01958 | 0.00890 | **0.06407** | 0.03477 |
| 0.50 | 0.01242 | 0.00604 | 0.05180 | 0.02467 |
| 0.70 | 0.01077 | 0.00552 | 0.01238 | 0.00542 |
| 1.00 | 0.00189 | 0.00081 | 0.00074 | 0.00034 |

Selected α = 0.10 for popularity — which independently reproduces the weight frozen in
Phase 1 — and α = 0.20 for recency. Held-out test partition, touched once (58,522
impressions):

| Ranking | Full R@10 | Full nDCG@10 | Impression AUC | Impression nDCG@10 |
|---|---:|---:|---:|---:|
| Neural only (α = 0) | 0.00187 | 0.00086 | 0.64076 | **0.39096** |
| + 24h click popularity, α = 0.10 | 0.01990 | 0.00891 | **0.64151** | 0.39005 |
| + 24h recency, α = 0.20 | **0.03669** | **0.01790** | 0.63919 | 0.38920 |

**Recency does not merely substitute for click popularity — it beats it**, by 84.4% on
Recall@10 and 100.9% on nDCG@10, while impression AUC moves by 0.2% and impression
nDCG@10 by 0.2%. Against the neural-only baseline, recency is a 19.6x retrieval lift
where popularity is 10.6x. The α = 0 rows are identical across both runs, which is the
internal check that only the prior changed.

Conclusions:

1. **The Phase 4 blocker is not a blocker.** The signal live news can supply is the
   better of the two on held-out data. Ingestion can proceed without inventing a
   cold-start click estimate.
2. **This measurement understates recency's live value.** 45,000 of the 65,238 catalog
   items never appear in the train impression log and therefore sit at the prior's
   floor, while a live pipeline knows every item's publication time exactly. The
   floor is imposed by MIND's log, not by the method.
3. **No future information is used.** First-seen times come from the train window and
   every evaluated impression is strictly later, so the prior is causally available at
   serving time — publication time is known before an article is served.
4. The serving default is now questionable rather than settled. `src/serve/app.py:296`
   still applies `0.9 * neural + 0.1 * popularity`; the measured configuration is
   `0.8 * neural + 0.2 * recency`. That change is **not** made here, because the demo's
   five reading profiles and screenshots were produced under the current scorer.
5. Standing caveat: MIND is one publisher ecosystem, and first-display is a proxy for
   publication. Neither is a claim about news recommendation in general.

Artifacts:

- `src/eval/evaluate_blend.py` (`--prior recency`, `freshness_scores`)
- `runs/blend-popularity-calibration.json`, `runs/blend-recency-calibration.json`
- `runs/blend-popularity-test.json`, `runs/blend-recency-test.json`

Reproduction:

```powershell
$ckpt = "runs\content-nemotron3-hard-20260731\best.pt"
python src\eval\evaluate_blend.py --checkpoint $ckpt --prior recency `
  --partition calibration --device cuda --output runs\blend-recency-calibration.json
python src\eval\evaluate_blend.py --checkpoint $ckpt --prior recency `
  --partition test --alphas 0 .2 --device cuda --output runs\blend-recency-test.json
```

## Phase 3a: NER arm comparison

Four mention detectors on the same 1,000 articles ordered by `item_id`, the same
twelve labels, the same 0.3 threshold, and one scorer. Every arm writes
`title_entities_<arm>` / `abstract_entities_<arm>` into the same parquet schema and
is read by the same `evaluate_annotations`, so no difference below can come from a
difference in how an arm was measured. The reference is 3,488 MIND surface-form
spans over 2,000 fields, of which 1,495 carry any reference entity.

| Arm | Predictions | Exact R | Overlap R | Exact P (full) | Exact P (restricted) | Exact F1 (restricted) |
|---|---:|---:|---:|---:|---:|---:|
| `nvidia/gliner-PII` (incumbent) | 5,107 | 0.7282 | 0.8294 | 0.4974 | **0.5603** | **0.6333** |
| `urchade/gliner_multi-v2.1` | 7,203 | 0.7632 | 0.8879 | 0.3696 | 0.4284 | 0.5488 |
| spaCy `en_core_web_trf` | 7,159 | 0.7437 | 0.9143 | 0.3623 | 0.4002 | 0.5204 |
| train-only gazetteer | 12,126 | **0.8125** | **0.9260** | 0.2337 | 0.2665 | 0.4014 |

Recall is identical on both denominators by construction, so it is reported once.

### Recall alone cannot select, because it tracks prediction volume

The ranking by recall is the exact reverse of the ranking by precision, and both
track the number of spans each arm emits. The gazetteer takes the recall crown by
predicting 12,126 spans against a 3,488-span reference — 3.5 references' worth of
guesses. That is not a detector winning; that is a detector spending.

Step 0 established that precision is bounded above by MIND's linker coverage and
made recall the primary signal. That reasoning still holds, but it was incomplete:
recall is only meaningful against a fixed prediction budget, and these arms do not
share one. Neither number selects an arm on its own, and the pair of them
under-determines the choice.

The one comparison the sample does support is between the two model arms, because
they landed at almost the same budget — 7,203 and 7,159 predictions, a 0.6%
difference. There they split: `gliner_multi` is better on exact recall (0.7632 vs
0.7437) and spaCy is better on boundary-tolerant recall (0.9143 vs 0.8879). An arm
that wins one recall metric and loses the other at matched volume is a tie, which is
the case [PLAN_NER.md](PLAN_NER.md) anticipated. Cost was not used as the tie-break
because no per-arm latency was measured; that is a gap in this run, not a finding.

The incumbent PII checkpoint posts the **best exact F1 of any arm** (0.6333). This
should be read as the metric behaving exactly as Step 0 predicted rather than as a
result: the most conservative arm scores best on a reference that rewards
abstention. It is the strongest available demonstration that F1 on this reference is
not a detector-quality ranking.

### The memorization probe: entities recur even when articles do not

The gazetteer holds 37,160 surface forms drawn from the 51,282 train-catalog
articles only. Forms an article supplied entirely by itself are withheld when that
same article is scored, otherwise every training article trivially retrieves its own
annotations.

| Arm | Exact R, train catalog (780) | Exact R, dev-only (220) | Δ |
|---|---:|---:|---:|
| `nvidia/gliner-PII` | 0.7257 | 0.7357 | +0.0100 |
| `urchade/gliner_multi-v2.1` | 0.7638 | 0.7615 | −0.0023 |
| spaCy `en_core_web_trf` | 0.7376 | 0.7615 | +0.0239 |
| train-only gazetteer | 0.8061 | **0.8313** | **+0.0252** |
| gazetteer, self-leak control | 0.9700 | 0.8313 | −0.1387 |

The plan expected gazetteer recall to collapse on dev-only articles while the neural
arms held. **It does not collapse. It rises**, and by more than any neural arm gains
on the same split. A lexicon built only from articles in the training catalog
recovers 83% of the exact mention spans in articles that were never in it.

The self-leak control is what makes this readable. Without leave-one-out, the
gazetteer scores 0.9700 on train-catalog articles — it is reciting their own
annotations — while the dev-only figure is unchanged at 0.8313, because a dev-only
article can never have contributed to a train-only gazetteer. The control moves
exactly the row it should and leaves the other untouched, so the 0.8313 is not a
leakage artifact.

This qualifies the headline Phase 1 finding rather than extending it. 46.29% of
dev-clicked articles are absent from the training catalog, but the *entities* in
those articles are largely not new. Item churn and entity churn are different
quantities in this dataset, and the cold-start problem the recommender faces does
not transfer to the entity layer. A cheap lexicon is a viable component of the
pipeline in a way that a cheap item model was not.

Case folding was tested and rejected: it costs recall as well as precision.

| Gazetteer variant | Forms | Predictions | Exact R | Exact P (restricted) |
|---|---:|---:|---:|---:|
| case-sensitive, leave-one-out (selected) | 37,160 | 12,126 | **0.8125** | **0.2665** |
| case-insensitive, leave-one-out | 37,160 | 16,904 | 0.7741 | 0.1850 |
| case-sensitive, self-leaking (control) | 37,160 | 12,237 | 0.9346 | 0.3034 |

Lowercasing adds 4,778 predictions and *loses* 3.8 recall points: short forms match
common words, and a spurious longer match consumes characters that a correct shorter
match would have claimed under longest-first, non-overlapping matching.

### Typed regex coverage — separate table, not comparable to the arms above

Scored against MIND spans, these types would post near-zero recall, because MIND's
reference is Wikidata-linked entities and money, percentages, dates and scores are
largely absent from it. That would measure the reference, not the extractor. Coverage
counts on the same 1,000 articles:

| Type | Spans | Articles (of 1,000) |
|---|---:|---:|
| date | 474 | 351 |
| company → ticker | 89 | 47 |
| score | 85 | 51 |
| money | 65 | 49 |
| time | 50 | 42 |
| percent | 24 | 15 |
| url | 4 | 4 |
| **total** | **791** | — |

Precision on a 100-span random audit (seed 42) is **97/100**. The audit was performed
by the assistant, not by an independent human annotator, and
`runs/typed-regex-audit-verdicts.json` records that along with every rejected span.

The aggregate hides where the risk is. All three errors are in the numeric patterns
that have no lexical anchor, and `score` alone accounts for two of eight sampled
spans — a locomotive wheel arrangement (`4-8-8-4`) and a hyphenated date (`11-11`).
Read `score` as roughly 0.75 precision, not 0.97. Separately, 57 of the 68 sampled
date spans are bare weekday names, which are correct but carry no absolute date
without the article timestamp, so date coverage is inflated relative to its value.

### Selection

`urchade/gliner_multi-v2.1` replaces `nvidia/gliner-PII` as the Newsflow mention
detector. It dominates the incumbent on the primary signal at every split — exact
recall 0.7632 vs 0.7282, overlap recall 0.8879 vs 0.8294 — and it is in-distribution
for the twelve-label news schema rather than a PII checkpoint borrowed because its
service happened to be running. It ties with spaCy on the metrics; the tie-break is
that GLiNER's label set can be re-pointed at news-specific types without retraining,
which is a product argument, not a measured one, and is labelled as such.

The gazetteer is **not** selected as a detector — 0.2665 precision is unusable
standalone — but it is retained as a component: it is the cheapest arm by a wide
margin, needs no model, and its cold-start behaviour is better than any neural arm's.

Two honest ceilings on all of the above. The four arms do not cleanly separate on
this reference, which is a partial trigger of this plan's own abandon condition:
MIND's entity labels are usable for *ordering* arms by recall but not for declaring
a detector good, and any future NER claim needs a reference annotated for detection
rather than for linking. And this remains one sample, one threshold, one label set —
threshold and label calibration are still deferred, and deliberately were not tuned
here, since tuning on the comparison sample and then reporting the comparison would
invalidate it.

Artifacts:

- `src/nlp/extract_entities_spacy.py`, `src/nlp/extract_entities_gazetteer.py`,
  `src/nlp/typed_regex.py`
- `runs/gliner-multi-ner-1000.json`, `runs/spacy-ner-1000.json`
- `runs/gazetteer-ner-1000.json` (+ `-nocase`, `-selfleak` variants)
- `runs/typed-regex-1000.json`, `runs/typed-regex-audit-sample.json`,
  `runs/typed-regex-audit-verdicts.json`

Reproduction:

```powershell
python src\nlp\extract_entities.py --local-model urchade/gliner_multi-v2.1 --limit 1000 `
  --device cuda --output data\processed\articles_ner_gliner_multi_1000.parquet `
  --report runs\gliner-multi-ner-1000.json

python -m spacy download en_core_web_trf
python -m src.nlp.extract_entities_spacy

python -m src.nlp.extract_entities_gazetteer                  # add --ignore-case / --keep-own-forms
python -m src.nlp.typed_regex
```

All four arms share the main environment. The spaCy arm was first run from a separate
venv on the assumption that `spacy-transformers` — which pins `transformers<4.53.3`
against the `transformers>=5` that `gliner` requires — was needed. It is not:
`en_core_web_trf` 3.8 depends on `spacy-curated-transformers`, which does not depend
on `transformers` at all. Re-running the arm in the main venv reproduced the isolated
run's report exactly, so the extra environment was dropped. Do not add
`spacy-transformers` to `requirements.txt`; it would reintroduce the conflict.
### Frozen paraphrase-query search benchmark

Protocol and leakage controls are preregistered in `SEARCH_BENCHMARK.md`; the exact
75-query manifest is `runs/search-benchmark-queries.json`. The first abstract-copy
diagnostic was discarded before this protocol because it leaked indexed text.

| Search arm | Recall@10 | MRR | Median latency |
|---|---:|---:|---:|
| Lexical scan | 0.160 | 0.125 | 940 ms |
| Nemotron exact retrieval | 0.180 | 0.107 | **43 ms** |
| Nemotron + frozen 0.8 reranker | **0.200** | **0.173** | 119 ms |

Semantic retrieval finds more targets and is roughly an order of magnitude faster than
the Python lexical scan, but its lower MRR means retrieval alone is not a clean quality
win. The frozen reranker corrects that ordering weakness.

**Read these as relative, not absolute.** Only the source article counts as relevant, so
a result that covers the same story from another outlet is scored as a miss — and on a
65,238-article news catalog with heavy duplication across outlets, that happens often.
The numbers are therefore a lower bound on retrieval quality, not a measurement of it.
They are still a fair ranking of the three arms, which is what the benchmark was built
to decide. Making them absolute would need graded judgments, or crediting any article in
the same duplicate cluster — the clustering from phase 3 now exists, so the second
option is the cheaper future correction.
