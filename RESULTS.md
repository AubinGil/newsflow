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
