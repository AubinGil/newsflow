"""Fine-tune a compact cross-encoder on MIND impression clicks."""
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


def behavior_path() -> Path:
    root = ROOT / "data" / "mind" / "MINDsmall_train"
    flat = root / "behaviors.tsv"
    return flat if flat.is_file() else root / "MINDsmall_train" / "behaviors.tsv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="cross-encoder/ms-marco-MiniLM-L6-v2")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "cross-encoder")
    parser.add_argument("--max-positives", type=int, default=50000)
    parser.add_argument("--negatives-per-positive", type=int, default=4)
    parser.add_argument("--history-items", type=int, default=5)
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    random.seed(args.seed)

    articles = pd.read_parquet(ROOT / "data" / "processed" / "articles.parquet")
    title = dict(zip(articles.news_id, articles.title))
    article_text = {
        row.news_id: f"{row.title}. {row.abstract}".strip()
        for row in articles.itertuples()
    }
    sentence_a, sentence_b, labels = [], [], []
    positive_count = 0
    with behavior_path().open(encoding="utf-8") as source:
        for line in source:
            _, _, _, history_text, impression_text = line.rstrip("\r\n").split("\t")
            history = history_text.split()[-args.history_items :]
            if not history:
                continue
            user_text = " [SEP] ".join(title[item] for item in history if item in title)
            positives, negatives = [], []
            for value in impression_text.split():
                item, _, label = value.rpartition("-")
                if item in article_text:
                    (positives if label == "1" else negatives).append(item)
            if not negatives:
                continue
            for positive in positives:
                sentence_a.append(user_text)
                sentence_b.append(article_text[positive])
                labels.append(1.0)
                sampled = random.choices(negatives, k=args.negatives_per_positive)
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
        "base_model": args.model, "positive_examples": positive_count,
        "total_pairs": len(dataset), "negatives_per_positive": args.negatives_per_positive,
        "history_items": args.history_items, "epochs": args.epochs,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()

