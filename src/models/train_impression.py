"""Train SASRec with hard negatives from actual MIND impression slates."""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "models"))
from sasrec import SASRec  # noqa: E402
from train import SequenceDataset, load_content, run_epoch  # noqa: E402


def behavior_path(split: str) -> Path:
    root = ROOT / "data" / "mind" / f"MINDsmall_{split}"
    flat = root / "behaviors.tsv"
    return flat if flat.is_file() else root / f"MINDsmall_{split}" / "behaviors.tsv"


class ImpressionTrainingDataset(Dataset):
    """One positive click versus negatives displayed in the same impression."""

    def __init__(
        self, path: Path, vocab: dict[str, int], max_len: int, negative_count: int
    ) -> None:
        self.max_len = max_len
        self.negative_count = negative_count
        self.examples: list[tuple[np.ndarray, int, np.ndarray, int]] = []
        user_indexes: dict[str, int] = {}
        with path.open(encoding="utf-8") as source:
            for line in source:
                _, user_id, _, history_text, impression_text = line.rstrip("\r\n").split("\t")
                user_index = user_indexes.setdefault(user_id, len(user_indexes))
                history = np.asarray(
                    [vocab[x] for x in history_text.split() if x in vocab],
                    dtype=np.int64,
                )
                if not len(history):
                    continue
                positives, negatives = [], []
                for value in impression_text.split():
                    article_id, _, label = value.rpartition("-")
                    if article_id not in vocab:
                        continue
                    (positives if label == "1" else negatives).append(vocab[article_id])
                if not negatives:
                    continue
                negative_array = np.asarray(negatives, dtype=np.int64)
                for positive in positives:
                    self.examples.append((history, positive, negative_array, user_index))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        history, positive, negatives, user_index = self.examples[index]
        inputs = np.zeros(self.max_len, dtype=np.int64)
        kept = history[-self.max_len :]
        inputs[-len(kept) :] = kept
        chosen = np.random.choice(
            negatives, size=self.negative_count, replace=len(negatives) < self.negative_count
        )
        return (
            torch.from_numpy(inputs),
            torch.tensor(positive, dtype=torch.long),
            torch.from_numpy(chosen.copy()),
            torch.tensor(user_index, dtype=torch.long),
        )


def train_epoch(
    model: SASRec,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_in_batch: bool,
) -> dict[str, float]:
    model.train()
    loss_total = hit_total = ndcg_total = examples = 0.0
    for inputs, positives, hard_negatives, user_indexes in loader:
        inputs = inputs.to(device, non_blocking=True)
        positives = positives.to(device, non_blocking=True)
        hard_negatives = hard_negatives.to(device, non_blocking=True)
        user_indexes = user_indexes.to(device, non_blocking=True)
        candidates = torch.cat((positives[:, None], hard_negatives), dim=1)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            users = model.encode_user(inputs)[:, -1]
            items = model.item_encoder(candidates)
            logits = torch.einsum("bd,bcd->bc", users, items)
            if use_in_batch and len(positives) > 1:
                positive_items = model.item_encoder(positives)
                in_batch = users @ positive_items.T
                false_negatives = (positives[:, None] == positives[None, :]) | (
                    user_indexes[:, None] == user_indexes[None, :]
                )
                in_batch.masked_fill_(false_negatives, -torch.inf)
                logits = torch.cat((logits, in_batch), dim=1)
            loss = nn.functional.cross_entropy(
                logits, torch.zeros(len(logits), dtype=torch.long, device=device)
            )
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()
        with torch.no_grad():
            rank = (logits[:, 1:] >= logits[:, :1]).sum(1) + 1
            hit_total += rank.le(10).sum().item()
            ndcg_total += torch.where(
                rank.le(10), 1.0 / torch.log2(rank.float() + 1), 0.0
            ).sum().item()
            count = len(rank)
            loss_total += loss.item() * count
            examples += count
    return {
        "loss": loss_total / examples,
        "hard_hit@10": hit_total / examples,
        "hard_ndcg@10": ndcg_total / examples,
        "examples": examples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=["id", "content", "hybrid"], default="content")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-len", type=int, default=50)
    parser.add_argument("--model-dim", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--negatives", type=int, default=20)
    parser.add_argument("--validation-negatives", type=int, default=100)
    parser.add_argument("--in-batch", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--content-embeddings", type=Path,
                        default=ROOT / "data" / "processed" / "article_embs.npz",
                        help="aligned embedding archive for content/hybrid variants")
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--dev-limit", type=int)
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    processed = ROOT / "data" / "processed"
    articles = pd.read_parquet(processed / "articles.parquet").sort_values("item_id")
    vocab = json.loads((processed / "item_vocab.json").read_text(encoding="utf-8"))
    num_items = int(articles.item_id.max())
    content = (
        load_content(args.content_embeddings, num_items)
        if args.variant != "id" else None
    )
    train_data = ImpressionTrainingDataset(
        behavior_path("train"), vocab, args.max_len, args.negatives
    )
    if args.train_limit:
        train_data.examples = train_data.examples[: args.train_limit]
    dev_frame = pd.read_parquet(processed / "dev_sequences.parquet")
    if args.dev_limit:
        dev_frame = dev_frame.head(args.dev_limit)
    dev_data = SequenceDataset(dev_frame, args.max_len, training=False)
    common = dict(
        batch_size=args.batch_size, num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    train_loader = DataLoader(train_data, shuffle=True, **common)
    dev_loader = DataLoader(dev_data, shuffle=False, **common)
    pool = torch.tensor(
        articles.loc[articles.in_train_catalog, "item_id"].to_numpy(),
        dtype=torch.long, device=device,
    )
    model = SASRec(
        num_items, args.max_len, args.model_dim, args.heads, args.layers,
        args.dropout, args.variant, content,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    run_dir = args.run_dir or ROOT / "runs" / (
        f"{args.variant}-hard-{time.strftime('%Y%m%d-%H%M%S')}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    config = vars(args) | {"run_dir": str(run_dir), "num_items": num_items,
                           "negative_source": "impression"}
    (run_dir / "config.json").write_text(
        json.dumps(config, indent=2, default=str) + "\n", encoding="utf-8"
    )
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        started = time.time()
        train_metrics = train_epoch(model, train_loader, optimizer, scaler, device, args.in_batch)
        dev_metrics = run_epoch(
            model, dev_loader, pool, args.validation_negatives, device, None, scaler
        )
        record = {"epoch": epoch, "seconds": round(time.time() - started, 2),
                  "train": train_metrics, "dev": dev_metrics}
        print(json.dumps(record), flush=True)
        with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(record) + "\n")
        checkpoint = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                      "epoch": epoch, "config": config, "metrics": record,
                      "num_items": num_items}
        torch.save(checkpoint, run_dir / "last.pt")
        if dev_metrics["loss"] < best:
            best = dev_metrics["loss"]
            torch.save(checkpoint, run_dir / "best.pt")
    print(f"checkpoints: {run_dir}")


if __name__ == "__main__":
    main()






