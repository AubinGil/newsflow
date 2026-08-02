"""Evaluate a trailing-window popularity/recency baseline on MIND dev."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "eval"))
from evaluate import dcg, impression_metrics  # noqa: E402

TIME_FORMAT = "%m/%d/%Y %I:%M:%S %p"


def behavior_path(split: str) -> Path:
    root = ROOT / "data" / "mind" / f"MINDsmall_{split}"
    flat = root / "behaviors.tsv"
    return flat if flat.is_file() else root / f"MINDsmall_{split}" / "behaviors.tsv"


def click_events(path: Path, vocab: dict[str, int]) -> list[tuple[datetime, int]]:
    events = []
    with path.open(encoding="utf-8") as source:
        for line in source:
            _, _, stamp, _, impressions = line.rstrip("\r\n").split("\t")
            timestamp = datetime.strptime(stamp, TIME_FORMAT)
            for value in impressions.split():
                article_id, _, label = value.rpartition("-")
                if label == "1" and article_id in vocab:
                    events.append((timestamp, vocab[article_id]))
    return events


def dev_rows(path: Path, vocab: dict[str, int]) -> list[tuple[list[int], list[int], list[int]]]:
    rows = []
    with path.open(encoding="utf-8") as source:
        for line in source:
            _, _, stamp, history_text, impressions = line.rstrip("\r\n").split("\t")
            history = [vocab[x] for x in history_text.split() if x in vocab]
            candidates, labels = [], []
            for value in impressions.split():
                article_id, _, label = value.rpartition("-")
                if article_id in vocab:
                    candidates.append(vocab[article_id])
                    labels.append(int(label))
            if candidates and 0 < sum(labels) < len(labels):
                rows.append((datetime.strptime(stamp, TIME_FORMAT), history, candidates, labels))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window-hours", type=float, default=48)
    parser.add_argument("--partition", choices=["all", "calibration", "test"], default="all")
    parser.add_argument("--calibration-fraction", type=float, default=0.2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    processed = ROOT / "data" / "processed"
    vocab = json.loads((processed / "item_vocab.json").read_text(encoding="utf-8"))
    events = click_events(behavior_path("train"), vocab)
    if not events:
        raise RuntimeError("no training clicks found")
    cutoff = max(timestamp for timestamp, _ in events) - timedelta(hours=args.window_hours)
    counts = Counter(item for timestamp, item in events if timestamp >= cutoff)
    scores = np.zeros(len(vocab) + 1, dtype=np.float64)
    for item, count in counts.items():
        scores[item] = count

    totals = {"auc": 0.0, "mrr": 0.0, "ndcg@5": 0.0, "ndcg@10": 0.0}
    full = {"recall@10": 0.0, "ndcg@10": 0.0}
    rows = dev_rows(behavior_path("dev"), vocab)
    rows.sort(key=lambda row: row[0])
    boundary = int(len(rows) * args.calibration_fraction)
    if args.partition == "calibration": rows = rows[:boundary]
    elif args.partition == "test": rows = rows[boundary:]
    # Stable global ordering: popularity descending, item ID ascending.
    global_order = np.lexsort((np.arange(len(scores)), -scores))
    for _, history, candidates, labels in rows:
        result = impression_metrics(np.asarray(labels), scores[candidates])
        for key in totals:
            totals[key] += result[key]
        seen = set(history)
        predicted = []
        for item in global_order:
            if item and item not in seen:
                predicted.append(int(item))
                if len(predicted) == 10:
                    break
        positives = {item for item, label in zip(candidates, labels) if label}
        hits = np.asarray([item in positives for item in predicted], dtype=np.float64)
        full["recall@10"] += hits.sum() / len(positives)
        ideal = np.ones(min(10, len(positives)), dtype=np.float64)
        full["ndcg@10"] += dcg(hits, 10) / dcg(ideal, 10)

    result = {
        "baseline": "trailing_click_popularity",
        "window_hours": args.window_hours,
        "training_clicks_in_window": int(sum(counts.values())),
        "impressions": len(rows),
        "partition": args.partition,
        "impression_ranking": {k: v / len(rows) for k, v in totals.items()},
        "full_catalog": {k: v / len(rows) for k, v in full.items()},
    }
    output = args.output or ROOT / "runs" / f"baseline-popularity-{args.window_hours:g}h.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"saved: {output}")


if __name__ == "__main__":
    main()


