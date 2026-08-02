"""Fine-tune a cross-encoder on retrieval-mined candidates from train impressions.

Positives are clicked articles (injected when retrieval missed them); negatives
are sampled from the frozen retriever's fused top-K for the same impression, so
training pairs match the candidate distribution the reranker sees at inference.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd
from datasets import Dataset
from sentence_transformers import CrossEncoder, CrossEncoderTrainer, CrossEncoderTrainingArguments
from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidates", type=Path,
        default=ROOT / "data" / "processed" / "reranker_candidates_nemotron3",
    )
    parser.add_argument("--model", default="cross-encoder/ms-marco-MiniLM-L6-v2")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "cross-encoder-mined")
    parser.add_argument("--max-positives", type=int, default=50000)
    parser.add_argument(
        "--retrieved-positives-only", action="store_true",
        help="train only on clicked articles the retriever placed in its top-K "
             "(rank >= 0), matching the population recoverable at inference",
    )
    parser.add_argument("--negatives-per-positive", type=int, default=4)
    parser.add_argument("--history-items", type=int, default=5)
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    random.seed(args.seed)

    articles = pd.read_parquet(
        ROOT / "data" / "processed" / "articles.parquet"
    ).sort_values("item_id")
    title = [""] + articles.title.tolist()
    article_text = [""] + [
        f"{row.title}. {row.abstract}".strip() for row in articles.itertuples()
    ]
    shards = sorted(args.candidates.glob("shard-*.parquet"))
    if not shards:
        raise RuntimeError(f"no mined shards found in {args.candidates}")
    mined = pd.concat([pd.read_parquet(shard) for shard in shards], ignore_index=True)
    order = list(range(len(mined)))
    random.shuffle(order)

    sentence_a, sentence_b, labels = [], [], []
    positive_count = 0
    for row_index in order:
        row = mined.iloc[row_index]
        history = [item for item in row.history[-args.history_items:] if item]
        if not len(history):
            continue
        user_text = " [SEP] ".join(title[item] for item in history)
        positive_mask = row.labels == 1
        if args.retrieved_positives_only:
            positive_mask &= row.ranks >= 0
        positives = row.candidates[positive_mask].tolist()
        negatives = row.candidates[row.labels == 0].tolist()
        if not negatives:
            continue
        for positive in positives:
            sentence_a.append(user_text)
            sentence_b.append(article_text[positive])
            labels.append(1.0)
            sampled = (
                random.sample(negatives, args.negatives_per_positive)
                if len(negatives) >= args.negatives_per_positive
                else random.choices(negatives, k=args.negatives_per_positive)
            )
            for negative in sampled:
                sentence_a.append(user_text)
                sentence_b.append(article_text[negative])
                labels.append(0.0)
            positive_count += 1
            if positive_count >= args.max_positives:
                break
        if positive_count >= args.max_positives:
            break

    dataset = Dataset.from_dict({
        "sentence_A": sentence_a, "sentence_B": sentence_b, "labels": labels
    }).shuffle(seed=args.seed)
    print(f"training pairs: {len(dataset):,} ({positive_count:,} positives)", flush=True)
    model = CrossEncoder(args.model, num_labels=1, max_length=args.max_length)
    training_args = CrossEncoderTrainingArguments(
        output_dir=str(args.output / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=2e-5,
        warmup_ratio=0.1,
        bf16=True,
        logging_steps=100,
        save_strategy="epoch",
        report_to="none",
        seed=args.seed,
    )
    trainer = CrossEncoderTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        loss=BinaryCrossEntropyLoss(model),
    )
    trainer.train()
    model.save_pretrained(str(args.output / "model"))
    metadata = {
        "base_model": args.model,
        "negative_source": "retrieval-mined fused top-K from train impressions",
        "retrieved_positives_only": args.retrieved_positives_only,
        "candidates": str(args.candidates),
        "positive_examples": positive_count,
        "total_pairs": len(dataset),
        "negatives_per_positive": args.negatives_per_positive,
        "history_items": args.history_items,
        "epochs": args.epochs,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
