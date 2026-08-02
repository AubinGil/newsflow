"""Sweep late-fusion weights for SASRec personalization plus popularity/recency."""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "eval"))
from evaluate import (  # noqa: E402
    dcg, impression_metrics, load_model, read_impressions, user_vectors,
)

TIME_FORMAT = "%m/%d/%Y %I:%M:%S %p"


def behavior_path(split: str) -> Path:
    root = ROOT / "data" / "mind" / f"MINDsmall_{split}"
    flat = root / "behaviors.tsv"
    return flat if flat.is_file() else root / f"MINDsmall_{split}" / "behaviors.tsv"


def popularity(vocab: dict[str, int], window_hours: float) -> np.ndarray:
    events = []
    with behavior_path("train").open(encoding="utf-8") as source:
        for line in source:
            _, _, stamp, _, impressions = line.rstrip("\r\n").split("\t")
            timestamp = datetime.strptime(stamp, TIME_FORMAT)
            for value in impressions.split():
                article_id, _, label = value.rpartition("-")
                if label == "1" and article_id in vocab:
                    events.append((timestamp, vocab[article_id]))
    cutoff = max(timestamp for timestamp, _ in events) - timedelta(hours=window_hours)
    counts = Counter(item for timestamp, item in events if timestamp >= cutoff)
    result = np.zeros(len(vocab) + 1, dtype=np.float32)
    for item, count in counts.items():
        result[item] = np.log1p(count)
    result = (result - result.mean()) / max(result.std(), 1e-8)
    return result


def first_seen(vocab: dict[str, int]) -> tuple[dict[int, datetime], datetime]:
    """Earliest impression timestamp per article, over displayed items, not clicks.

    MIND ships no publication timestamp, so first appearance in the behaviour log is
    the closest available proxy. What matters for live ingestion is that this needs
    only a *timestamp* and not a click: an RSS item supplies one directly in its
    pubDate, whereas it cannot supply a click count.
    """
    earliest: dict[int, datetime] = {}
    latest = None
    with behavior_path("train").open(encoding="utf-8") as source:
        for line in source:
            _, _, stamp, _, impressions = line.rstrip("\r\n").split("\t")
            timestamp = datetime.strptime(stamp, TIME_FORMAT)
            latest = timestamp if latest is None else max(latest, timestamp)
            for value in impressions.split():
                article_id, _, _ = value.rpartition("-")
                item = vocab.get(article_id)
                if item is not None and (item not in earliest or timestamp < earliest[item]):
                    earliest[item] = timestamp
    return earliest, latest


def freshness_scores(
    earliest: dict[int, datetime], latest: datetime, size: int, window_hours: float
) -> np.ndarray:
    """Shape first-seen timestamps into a prior with `popularity`'s exact structure.

    `popularity` is log1p(clicks inside the trailing window), zero outside it, then
    standardized. This is log1p(hours of window remaining), zero outside it, then
    standardized the same way. Same support, same log shape, same normalization — so
    the comparison isolates click count against age rather than the shaping.
    """
    result = np.zeros(size, dtype=np.float32)
    for item, timestamp in earliest.items():
        age_hours = (latest - timestamp).total_seconds() / 3600
        result[item] = np.log1p(max(0.0, window_hours - age_hours))
    return (result - result.mean()) / max(result.std(), 1e-8)


def recency(vocab: dict[str, int], window_hours: float) -> np.ndarray:
    earliest, latest = first_seen(vocab)
    return freshness_scores(earliest, latest, len(vocab) + 1, window_hours)


PRIORS = {"popularity": popularity, "recency": recency}


def row_standardize(values: torch.Tensor) -> torch.Tensor:
    finite = torch.isfinite(values)
    safe = torch.where(finite, values, 0)
    count = finite.sum(1, keepdim=True).clamp_min(1)
    mean = safe.sum(1, keepdim=True) / count
    variance = torch.where(finite, (values - mean).square(), 0).sum(1, keepdim=True) / count
    result = (values - mean) / variance.sqrt().clamp_min(1e-6)
    return torch.where(finite, result, values)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--alphas", type=float, nargs="+",
                        default=[0, .05, .1, .2, .3, .5, .7, 1])
    parser.add_argument("--window-hours", type=float, default=24)
    parser.add_argument("--prior", choices=sorted(PRIORS), default="popularity",
                        help="late-fusion signal blended with the neural score")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--partition", choices=["all", "calibration", "test"], default="all")
    parser.add_argument("--calibration-fraction", type=float, default=0.2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if any(alpha < 0 or alpha > 1 for alpha in args.alphas):
        parser.error("alphas must be between 0 and 1")

    device = torch.device(args.device)
    model, checkpoint = load_model(args.checkpoint, device)
    vocab = json.loads(
        (ROOT / "data" / "processed" / "item_vocab.json").read_text(encoding="utf-8")
    )
    rows = read_impressions(behavior_path("dev"), vocab, args.limit)
    rows.sort(key=lambda row: row.timestamp)
    boundary = int(len(rows) * args.calibration_fraction)
    if args.partition == "calibration":
        rows = rows[:boundary]
    elif args.partition == "test":
        rows = rows[boundary:]
    pop_np = PRIORS[args.prior](vocab, args.window_hours)
    pop = torch.from_numpy(pop_np).to(device)
    item_count = len(pop_np)
    item_ids = torch.arange(item_count, device=device)
    with torch.inference_mode(), torch.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        all_items = model.item_encoder(item_ids).float()

    totals = {
        alpha: {
            "impression": {"auc": 0., "mrr": 0., "ndcg@5": 0., "ndcg@10": 0.},
            "full": {"recall@10": 0., "ndcg@10": 0.},
        }
        for alpha in args.alphas
    }
    started = time.time()
    for offset in range(0, len(rows), args.batch_size):
        batch = rows[offset : offset + args.batch_size]
        users = user_vectors(model, batch, device)
        for index, row in enumerate(batch):
            ids = torch.tensor(row.candidates, dtype=torch.long, device=device)
            with torch.inference_mode():
                neural = torch.mv(model.item_encoder(ids).float(), users[index])
            neural = row_standardize(neural[None, :])[0]
            candidate_pop = pop[ids]
            candidate_pop = row_standardize(candidate_pop[None, :])[0]
            labels = np.asarray(row.labels)
            for alpha in args.alphas:
                scores = ((1 - alpha) * neural + alpha * candidate_pop).cpu().numpy()
                metrics = impression_metrics(labels, scores)
                for key, value in metrics.items():
                    totals[alpha]["impression"][key] += value

        with torch.inference_mode():
            neural_all = users @ all_items.T
            neural_all[:, 0] = -torch.inf
            for index, row in enumerate(batch):
                neural_all[
                    index, torch.tensor(row.history, dtype=torch.long, device=device)
                ] = -torch.inf
            neural_all = row_standardize(neural_all)
            for alpha in args.alphas:
                scores = (1 - alpha) * neural_all + alpha * pop[None, :]
                top10 = scores.topk(10, dim=1).indices.cpu().numpy()
                for row, predicted in zip(batch, top10):
                    positives = {
                        item for item, label in zip(row.candidates, row.labels) if label
                    }
                    hits = np.asarray(
                        [item in positives for item in predicted], dtype=np.float64
                    )
                    totals[alpha]["full"]["recall@10"] += hits.sum() / len(positives)
                    ideal = np.ones(min(10, len(positives)), dtype=np.float64)
                    totals[alpha]["full"]["ndcg@10"] += dcg(hits, 10) / dcg(ideal, 10)
        completed = min(offset + args.batch_size, len(rows))
        if completed % (args.batch_size * 20) == 0 or completed == len(rows):
            print(f"evaluated {completed:,}/{len(rows):,} ({time.time()-started:.1f}s)",
                  flush=True)

    results = []
    for alpha in args.alphas:
        results.append({
            "alpha": alpha,
            "impression_ranking": {
                key: value / len(rows)
                for key, value in totals[alpha]["impression"].items()
            },
            "full_catalog": {
                key: value / len(rows)
                for key, value in totals[alpha]["full"].items()
            },
        })
    result = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": checkpoint["epoch"],
        "prior": args.prior,
        "window_hours": args.window_hours,
        "impressions": len(rows),
        "partition": args.partition,
        "score": f"(1-alpha)*standardized_neural + alpha*standardized_log_{args.prior}",
        "results": results,
    }
    output = args.output or args.checkpoint.parent / "evaluation-blend.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"saved: {output}")


if __name__ == "__main__":
    main()


