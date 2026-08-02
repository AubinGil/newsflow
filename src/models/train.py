"""Train SASRec-ID, SASRec-Content, or hybrid on prepared MIND sequences."""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from sasrec import SASRec

ROOT = Path(__file__).resolve().parents[2]


class SequenceDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, max_len: int, training: bool) -> None:
        self.sequences = [np.asarray(x, dtype=np.int64) for x in frame.item_ids]
        self.history_lengths = frame.history_length.to_numpy(dtype=np.int64)
        self.max_len = max_len
        self.training = training

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        sequence = self.sequences[index]
        window = self.max_len + 1
        if len(sequence) > window:
            start = (
                random.randint(0, len(sequence) - window)
                if self.training
                else len(sequence) - window
            )
            sequence = sequence[start : start + window]
            history_length = max(0, self.history_lengths[index] - start)
        else:
            history_length = self.history_lengths[index]
        inputs = np.zeros(self.max_len, dtype=np.int64)
        targets = np.zeros(self.max_len, dtype=np.int64)
        mask = np.zeros(self.max_len, dtype=np.bool_)
        pairs = max(0, len(sequence) - 1)
        if pairs:
            inputs[-pairs:] = sequence[:-1]
            targets[-pairs:] = sequence[1:]
        if self.training:
            if pairs:
                mask[-pairs:] = True
        else:
            # A target at original sequence index j is dev data when j >= history_length.
            first_dev_pair = max(0, history_length - 1)
            valid = max(0, pairs - first_dev_pair)
            if valid:
                mask[-valid:] = True
        return (
            torch.from_numpy(inputs),
            torch.from_numpy(targets),
            torch.from_numpy(mask),
        )


def load_content(path: Path, num_items: int) -> torch.Tensor:
    archive = np.load(path)
    item_ids = archive["item_ids"].astype(np.int64)
    embeddings = archive["embeddings"].astype(np.float32)
    expected = np.arange(1, num_items + 1)
    if not np.array_equal(item_ids, expected):
        raise ValueError("article embeddings are not aligned to contiguous item IDs")
    matrix = np.zeros((num_items + 1, embeddings.shape[1]), dtype=np.float32)
    matrix[item_ids] = embeddings
    return torch.from_numpy(matrix)


def negatives(
    targets: torch.Tensor, pool: torch.Tensor, count: int
) -> torch.Tensor:
    indexes = torch.randint(
        len(pool), (*targets.shape, count), device=targets.device
    )
    sampled = pool[indexes]
    collisions = sampled.eq(targets.unsqueeze(-1))
    while collisions.any():
        sampled[collisions] = pool[
            torch.randint(len(pool), (int(collisions.sum()),), device=targets.device)
        ]
        collisions = sampled.eq(targets.unsqueeze(-1))
    return sampled


def run_epoch(
    model: SASRec,
    loader: DataLoader,
    candidate_pool: torch.Tensor,
    negative_count: int,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.amp.GradScaler,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    loss_total = hit_total = ndcg_total = examples = 0.0
    for inputs, targets, mask in loader:
        inputs, targets, mask = (
            inputs.to(device, non_blocking=True),
            targets.to(device, non_blocking=True),
            mask.to(device, non_blocking=True),
        )
        negative_ids = negatives(targets, candidate_pool, negative_count)
        candidates = torch.cat((targets.unsqueeze(-1), negative_ids), dim=-1)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training), torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            logits = model.sampled_logits(inputs, candidates)
            valid_logits = logits[mask]
            loss = nn.functional.cross_entropy(
                valid_logits, torch.zeros(len(valid_logits), dtype=torch.long, device=device)
            )
        if training:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
        with torch.no_grad():
            rank = (valid_logits[:, 1:] >= valid_logits[:, :1]).sum(1) + 1
            hit_total += rank.le(10).sum().item()
            ndcg_total += torch.where(
                rank.le(10), 1.0 / torch.log2(rank.float() + 1), 0.0
            ).sum().item()
            batch_examples = len(rank)
            loss_total += loss.item() * batch_examples
            examples += batch_examples
    return {
        "loss": loss_total / max(examples, 1),
        "sampled_hit@10": hit_total / max(examples, 1),
        "sampled_ndcg@10": ndcg_total / max(examples, 1),
        "examples": int(examples),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=["id", "content", "hybrid"], default="content")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-len", type=int, default=50)
    parser.add_argument("--model-dim", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--negatives", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--train-limit", type=int, help="limit users for smoke tests")
    parser.add_argument("--dev-limit", type=int, help="limit users for smoke tests")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable; install a CUDA PyTorch build or use --device cpu")

    processed = ROOT / "data" / "processed"
    articles = pd.read_parquet(processed / "articles.parquet").sort_values("item_id")
    num_items = int(articles.item_id.max())
    content = (
        load_content(processed / "article_embs.npz", num_items)
        if args.variant != "id"
        else None
    )
    train_frame = pd.read_parquet(processed / "train_sequences.parquet")
    dev_frame = pd.read_parquet(processed / "dev_sequences.parquet")
    if args.train_limit:
        train_frame = train_frame.head(args.train_limit)
    if args.dev_limit:
        dev_frame = dev_frame.head(args.dev_limit)
    train_data = SequenceDataset(train_frame, args.max_len, training=True)
    dev_data = SequenceDataset(dev_frame, args.max_len, training=False)
    loader_args = dict(
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    train_loader = DataLoader(train_data, shuffle=True, **loader_args)
    dev_loader = DataLoader(dev_data, shuffle=False, **loader_args)
    train_pool = torch.tensor(
        articles.loc[articles.in_train_catalog, "item_id"].to_numpy(),
        dtype=torch.long,
        device=device,
    )
    model = SASRec(
        num_items, args.max_len, args.model_dim, args.heads, args.layers,
        args.dropout, args.variant, content
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    run_dir = args.run_dir or ROOT / "runs" / (
        f"{args.variant}-{time.strftime('%Y%m%d-%H%M%S')}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(
        json.dumps(vars(args) | {"run_dir": str(run_dir), "num_items": num_items},
                   indent=2, default=str) + "\n"
    )

    best = math.inf
    for epoch in range(1, args.epochs + 1):
        started = time.time()
        train_metrics = run_epoch(
            model, train_loader, train_pool, args.negatives, device, optimizer, scaler
        )
        dev_metrics = run_epoch(
            model, dev_loader, train_pool, args.negatives, device, None, scaler
        )
        record = {
            "epoch": epoch, "seconds": round(time.time() - started, 2),
            "train": train_metrics, "dev": dev_metrics,
        }
        print(json.dumps(record), flush=True)
        with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(record) + "\n")
        checkpoint = {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "epoch": epoch, "config": vars(args), "metrics": record,
            "num_items": num_items,
        }
        torch.save(checkpoint, run_dir / "last.pt")
        if dev_metrics["loss"] < best:
            best = dev_metrics["loss"]
            torch.save(checkpoint, run_dir / "best.pt")
    print(f"checkpoints: {run_dir}")


if __name__ == "__main__":
    main()



