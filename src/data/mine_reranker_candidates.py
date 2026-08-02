"""Mine fused-retrieval top-K candidates from train impressions for reranker training.

Runs the frozen retrieval checkpoint with the inference-time fused scorer
((1-alpha) * standardized neural + alpha * standardized log-popularity) over
MIND train impressions only, records the top-K candidates with their retrieval
rank and score, and injects clicked articles that retrieval missed (rank -1).
Output is sharded parquet; completed shards are skipped on restart.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "eval"))
from evaluate import load_model, read_impressions, user_vectors  # noqa: E402
from evaluate_blend import behavior_path, popularity, row_standardize  # noqa: E402


def mine_shard(
    rows, first_index, model, item_vectors, pop, args, device
) -> pd.DataFrame:
    records = []
    for offset in range(0, len(rows), args.batch_size):
        batch = rows[offset:offset + args.batch_size]
        users = user_vectors(model, batch, device)
        with torch.inference_mode():
            neural = users @ item_vectors.T
        neural = neural.clone()
        neural[:, 0] = -torch.inf
        for index, row in enumerate(batch):
            neural[index, torch.tensor(row.history, dtype=torch.long, device=device)] = -torch.inf
        fused = (1 - args.alpha) * row_standardize(neural) + args.alpha * pop[None, :]
        top = fused.topk(args.retrieve_k, dim=1)
        top_ids = top.indices.cpu().numpy()
        top_scores = top.values.cpu().numpy()
        fused_cpu = fused.cpu().numpy()
        for index, row in enumerate(batch):
            history_set = set(row.history)
            positives = [
                item for item, label in zip(row.candidates, row.labels)
                if label and item not in history_set
            ]
            if not positives:
                continue
            candidates = top_ids[index].tolist()
            scores = top_scores[index].tolist()
            ranks = list(range(args.retrieve_k))
            retrieved = set(candidates)
            for item in positives:
                if item not in retrieved:
                    candidates.append(item)
                    scores.append(float(fused_cpu[index, item]))
                    ranks.append(-1)
            positive_set = set(positives)
            labels = [int(item in positive_set) for item in candidates]
            records.append({
                "impression_index": first_index + offset + index,
                "timestamp": row.timestamp.isoformat(),
                "history": np.asarray(row.history[-50:], dtype=np.int32),
                "candidates": np.asarray(candidates, dtype=np.int32),
                "ranks": np.asarray(ranks, dtype=np.int16),
                "scores": np.asarray(scores, dtype=np.float32),
                "labels": np.asarray(labels, dtype=np.int8),
            })
    return pd.DataFrame.from_records(records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path,
        default=ROOT / "runs" / "content-nemotron3-hard-20260731" / "best.pt",
    )
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "data" / "processed" / "reranker_candidates_nemotron3",
    )
    parser.add_argument("--retrieve-k", type=int, default=100)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--window-hours", type=float, default=24)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--shard-size", type=int, default=16384)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)
    model, checkpoint = load_model(args.checkpoint, device)
    vocab = json.loads(
        (ROOT / "data" / "processed" / "item_vocab.json").read_text(encoding="utf-8")
    )
    rows = read_impressions(behavior_path("train"), vocab, args.limit)
    print(f"train impressions with a click and a non-click: {len(rows):,}", flush=True)
    pop = torch.from_numpy(popularity(vocab, args.window_hours)).to(device)
    ids = torch.arange(checkpoint["num_items"] + 1, device=device)
    with torch.inference_mode(), torch.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        item_vectors = torch.cat([
            model.item_encoder(chunk).float() for chunk in ids.split(4096)
        ])

    args.output.mkdir(parents=True, exist_ok=True)
    shard_count = (len(rows) + args.shard_size - 1) // args.shard_size
    for shard_index in range(shard_count):
        path = args.output / f"shard-{shard_index:05d}.parquet"
        if path.is_file():
            print(f"shard {shard_index + 1}/{shard_count} exists, skipping", flush=True)
            continue
        first = shard_index * args.shard_size
        frame = mine_shard(
            rows[first:first + args.shard_size], first,
            model, item_vectors, pop, args, device,
        )
        temp = path.with_suffix(".parquet.tmp")
        frame.to_parquet(temp, index=False)
        temp.replace(path)
        print(
            f"shard {shard_index + 1}/{shard_count}: "
            f"{len(frame):,} impressions -> {path.name}",
            flush=True,
        )

    positives = injected = impressions = 0
    for shard_index in range(shard_count):
        frame = pd.read_parquet(args.output / f"shard-{shard_index:05d}.parquet")
        impressions += len(frame)
        for ranks, labels in zip(frame.ranks, frame.labels):
            positives += int(labels.sum())
            injected += int((ranks == -1).sum())
    meta = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": checkpoint["epoch"],
        "source": "MINDsmall_train behaviors only",
        "score": "(1-alpha)*standardized_neural + alpha*standardized_log_popularity",
        "alpha": args.alpha,
        "window_hours": args.window_hours,
        "retrieve_k": args.retrieve_k,
        "impressions": impressions,
        "positives": positives,
        "injected_positives": injected,
        "train_positive_recall_at_k": 1 - injected / max(positives, 1),
    }
    (args.output / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
