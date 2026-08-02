# Phase 3a — NER checkpoint comparison

Detail plan for the NER half of [PLAN.md](PLAN.md) Phase 3. Duplicate detection is
tracked separately and is not in scope here.

## The question

The current NER row in [RESULTS.md](RESULTS.md) uses `nvidia/gliner-PII` — a
PII-specialized checkpoint reused with a twelve-label news schema because it was the
service already running locally. It reports exact P 0.4974 / R 0.7282 / F1 0.5910 on
1,000 MIND articles.

That is a convenience result, not a selection. This phase answers two things:

1. **Which mention detector should Newsflow use** — and how much of the current
   number is the wrong checkpoint versus a hard task?
2. **How much of news NER is memorization?** MIND ships gold surface forms. A
   gazetteer built from the training catalog alone measures how far you get by
   recognizing strings you have already seen — which connects directly to the
   46.29% cold-start finding that is the headline result of Phase 1.

## Step 0 — Fix the metric first (blocking) — **DONE**

Landed. Both denominators are reported, the existing run was re-scored from its
annotation parquet without re-running inference (`--rescore`), and the measured
effect is written up in RESULTS.md: +6.29 exact precision points, recall unchanged
at 0.7282 by construction. The bias is real and worth correcting, but it does not
rescue the PII checkpoint, which still over-predicts at 0.5603. Steps 1–4 below are
now interpretable.

Original reasoning, retained:

Nothing else in this plan is interpretable until this lands. Comparing checkpoints
on the current denominator ranks them by how closely they mimic MIND's entity
linker, not by detection quality.

Two known biases, both documented in RESULTS.md:

- MIND annotates **Wikidata-linked** entities only. A correctly detected mention its
  linker could not resolve scores as a false positive, so precision is bounded above
  by linker coverage.
- Only 1,495 of the 2,000 scored title/abstract fields carry any reference entity,
  yet predictions on the other 505 still count against precision. Achievable
  precision on those fields is zero regardless of model.

Net effect: the metric **rewards under-prediction**. A model that abstains on
unlinkable entities outscores one that finds them.

Change in `src/nlp/extract_entities.py::evaluate_annotations`:

- Report scores on **two denominators** — `full` (all fields, current behaviour,
  retained for continuity) and `restricted` (fields with at least one reference
  entity). Never report one without the other.
- Treat **recall as the primary selection signal**; precision is reported as a
  bounded-above diagnostic, labelled as such.
- Keep the existing exact and overlap policies unchanged so old runs stay comparable.

Extend `tests/test_extract_entities.py` with a fixture where one field has zero
reference entities, asserting the two denominators diverge in the expected direction.

**Exit:** re-scored `runs/gliner-ner-1000.json` under both denominators, RESULTS.md
table updated, prior number preserved and explained rather than overwritten.

## Step 1 — `urchade/gliner_multi-v2.1` (in-distribution zero-shot)

Same harness, same 1,000 articles ordered by `item_id`, same twelve labels, same
0.3 threshold. Only the checkpoint changes:

```powershell
python src\nlp\extract_entities.py --local-model urchade/gliner_multi-v2.1 --limit 1000
```

This is the same experimental shape as the BGE → Nemotron encoder swap in Phase 1
(fixed architecture, fixed seed, fixed sample, swap the encoder, report the delta),
and it should be presented that way.

Licensing was checked before committing to this arm, since the repository is public:
`urchade/gliner_multi-v2.1` and `urchade/gliner_large-v2.1` are both **apache-2.0**
(verified against the Hugging Face model metadata API), and `nvidia/gliner-PII`, used
for the existing row, is under the NVIDIA Open Model License, whose card states it is
ready for commercial and non-commercial use. No arm here carries a non-commercial
restriction.

Run it in-process with `--local-model` rather than through the HTTP service. The
service exists only because a local one happened to be running when the first result
was produced; it is retained for reproducing that row and as a contract reference, but
it is not a requirement of this phase. In-process keeps all four arms on equal
operational footing — no arm needs a server.

## Step 2 — spaCy `en_core_web_trf` (supervised baseline)

Already stubbed in `requirements.txt`. Needs `spacy` + `spacy-transformers`, runs on
CPU, deterministic, no service.

**No label mapping is required.** `evaluate_annotations` scores mention detection
only — labels and Wikidata IDs are explicitly out of scope — so spaCy's OntoNotes
inventory can be consumed as-is by taking every entity span it emits. This keeps the
comparison clean and avoids a hand-built type mapping that would itself need
defending.

Write `src/nlp/extract_entities_spacy.py` emitting the **same parquet schema** as the
GLiNER path (`title_entities_spacy`, `abstract_entities_spacy`) so a single scorer
serves all arms.

Worth stating plainly: this repository's recurring result is that the cheap baseline
is competitive — TF-IDF against fine-tuned transformers, FAISS exact against HNSW. A
supervised 2019-era pipeline beating zero-shot GLiNER would be a genuine finding, not
a filler row, and it should be reported as prominently as the reverse would be.

## Step 3 — Train-only gazetteer (the memorization probe)

The most interesting arm for this repository specifically.

- Build a surface-form gazetteer from `title_entities` / `abstract_entities` of
  articles where `in_train_catalog` is true. **Train catalog only** — building it
  from the union catalog leaks the evaluation answers and invalidates the arm.
- Match with longest-first, non-overlapping Aho-Corasick (`pyahocorasick`, or a trie
  if the dependency is unwanted). Case-sensitive first; case-insensitive as a variant.
- Score through the same harness.

**Report it split by cold-start status**: articles in the train catalog versus
dev-only articles. The expected result is that gazetteer recall degrades sharply on
dev-only articles while the neural arms hold up. If that holds, it ties entity
extraction to item churn and makes the Phase 1 cold-start finding a property of the
whole pipeline rather than one model. If it does *not* hold — if the gazetteer stays
strong on unseen articles — that is the more interesting result, because it says news
entities recur even when articles do not. Report whichever occurs.

## Step 4 — Typed regex pass (separate table, not an NER arm)

Regex will not find people, organizations or locations; an entity-detection arm built
on it would post recall near zero and prove nothing. Scope it to what regex genuinely
owns and is dense in news text:

- money, percentages, dates and times
- sports scores (`49-27`)
- URLs
- **stock tickers** (`\$[A-Z]{1,5}\b` plus a company→ticker map) — on-domain for the
  News/Books/**Stocks** target and the one type where regex plus a gazetteer beats a
  neural detector

**Do not score this against MIND spans.** MIND's reference is Wikidata-linked
entities; money, percentages and dates largely are not in it, so scoring regex on
that denominator would report failure where there is none. Report typed coverage
counts on the 1,000-article sample plus manual precision on a 100-span audit, in its
own table, explicitly not comparable to the arms above.

## Deliverable — **DONE**

Landed in RESULTS.md under "Phase 3a: NER arm comparison". Recall is identical on both
denominators by construction, so it is one column:

| Arm | Predictions | R (both) | Restricted P | Full P | Notes |
|---|---:|---:|---:|---:|---|
| `nvidia/gliner-PII` (was current) | 5,107 | 0.7282 | 0.5603 | 0.4974 | off-distribution checkpoint |
| `urchade/gliner_multi-v2.1` | 7,203 | 0.7632 | 0.4284 | 0.3696 | **selected** |
| spaCy `en_core_web_trf` | 7,159 | 0.7437 | 0.4002 | 0.3623 | supervised, ties GLiNER |
| train-only gazetteer | 12,126 | 0.8125 | 0.2665 | 0.2337 | best recall, unusable precision |

Three results the plan did not anticipate, all written up in RESULTS.md:

1. **Recall tracks prediction volume**, so recall-leading does not by itself select an
   arm. Step 0 was right that precision is unreliable here and wrong to conclude that
   recall alone is therefore sufficient. Only the two model arms are directly
   comparable, because only they landed at the same budget — and they tie.
2. **The incumbent PII checkpoint posts the best exact F1.** That is the metric
   rewarding abstention exactly as Step 0 predicted, and it is the cleanest available
   evidence that F1 on this reference does not rank detectors.
3. **Gazetteer recall rises on cold-start articles** (0.8313 dev-only vs 0.8061
   train-catalog), the opposite of the predicted collapse, with a self-leak control
   confirming it is not leakage. Item churn does not imply entity churn.

Steps 1–4 are complete. What remains open is threshold and label calibration on a
separate sample, still deliberately deferred, and per-arm latency, which was never
measured and so could not serve as the tie-break this plan called for.

## Non-goals and honest ceilings

- **No entity linking.** No Wikidata resolution, no normalization to canonical names.
  Mention detection only, as now.
- **No fine-tuning.** Every arm is zero-shot, supervised-off-the-shelf, or lexical.
  Do not let a future write-up imply a trained NER model.
- **One sample, one threshold.** 1,000 articles ordered by `item_id`, threshold 0.3
  unchanged from the current run. Threshold and label-set calibration stay deferred to
  a separate calibration sample — do not tune on the comparison sample and then report
  the comparison.
- **Single dataset.** MIND is one publisher ecosystem (MSN). Nothing here generalizes
  to other news distributions and should not be claimed to.

## What would abandon or change this plan

- If Step 0 shows the restricted denominator barely moves the numbers, the whole
  bias argument is weaker than stated and RESULTS.md should say so rather than
  quietly keeping the caveat.
- If two arms land within noise of each other, report the tie and pick on cost
  (spaCy and the gazetteer need no GPU service) rather than manufacturing a winner.
- If MIND's annotation sparsity turns out to be severe enough that no arm separates,
  the honest outcome is that MIND's entity labels are unfit for detector selection —
  which is a publishable negative result and should be written up as one, not hidden.
