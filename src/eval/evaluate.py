"""Deterministic MIND impression-ranking and full-catalog evaluation."""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "models"))
from sasrec import SASRec  # noqa: E402
from train import load_content  # noqa: E402


@dataclass
class Impression:
    timestamp: datetime
    history: list[int]
    candidates: list[int]
    labels: list[int]


def read_impressions(path: Path, vocab: dict[str, int], limit: int | None) -> list[Impression]:
    rows = []
    with path.open(encoding="utf-8") as source:
        for line_no, line in enumerate(source, 1):
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) != 5:
                raise ValueError(f"{path}:{line_no}: expected 5 fields")
            _, _, timestamp_text, history_text, impression_text = fields
            history = [vocab[item] for item in history_text.split() if item in vocab]
            candidates, labels = [], []
            for value in impression_text.split():
                article_id, separator, label = value.rpartition("-")
                if not separator or label not in {"0", "1"}:
                    raise ValueError(f"{path}:{line_no}: invalid candidate {value!r}")
                if article_id in vocab:
                    candidates.append(vocab[article_id])
                    labels.append(int(label))
            if candidates and 0 < sum(labels) < len(labels):
                rows.append(Impression(datetime.strptime(timestamp_text, "%m/%d/%Y %I:%M:%S %p"), history, candidates, labels))
                if limit is not None and len(rows) >= limit:
                    break
    return rows


def load_model(checkpoint_path: Path, device: torch.device) -> tuple[SASRec, dict]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    num_items = checkpoint["num_items"]
    content = None
    if config["variant"] != "id":
        embeddings_path = Path(config.get(
            "content_embeddings", ROOT / "data" / "processed" / "article_embs.npz"
        ))
        content = load_content(embeddings_path, num_items)
    model = SASRec(
        num_items=num_items,
        max_len=config["max_len"],
        model_dim=config["model_dim"],
        num_heads=config["heads"],
        num_layers=config["layers"],
        dropout=config["dropout"],
        variant=config["variant"],
        content_embeddings=content,
    )
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    return model, checkpoint


def user_vectors(
    model: SASRec, rows: list[Impression], device: torch.device
) -> torch.Tensor:
    model_dim = model.position_embedding.embedding_dim
    result = torch.zeros(len(rows), model_dim, device=device)
    nonempty = [index for index, row in enumerate(rows) if row.history]
    if not nonempty:
        return result
    inputs = torch.zeros(
        len(nonempty), model.max_len, dtype=torch.long, device=device
    )
    for output_index, row_index in enumerate(nonempty):
        history = rows[row_index].history[-model.max_len :]
        inputs[output_index, -len(history) :] = torch.tensor(history, device=device)
    with torch.inference_mode(), torch.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        result[nonempty] = model.encode_user(inputs)[:, -1].float()
    return result


def dcg(labels: np.ndarray, k: int) -> float:
    labels = labels[:k]
    if not len(labels):
        return 0.0
    return float((labels / np.log2(np.arange(2, len(labels) + 2))).sum())


def impression_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    positives, negatives = scores[labels == 1], scores[labels == 0]
    auc = (
        (positives[:, None] > negatives).mean()
        + 0.5 * (positives[:, None] == negatives).mean()
    )
    ranked = labels[np.argsort(-scores, kind="stable")]
    positive_ranks = np.flatnonzero(ranked) + 1
    ideal = np.sort(labels)[::-1]
    return {
        "auc": float(auc),
        "mrr": float((1.0 / positive_ranks).mean()),
        "ndcg@5": dcg(ranked, 5) / max(dcg(ideal, 5), 1e-12),
        "ndcg@10": dcg(ranked, 10) / max(dcg(ideal, 10), 1e-12),
    }


def evaluate(
    model: SASRec,
    rows: list[Impression],
    device: torch.device,
    batch_size: int,
    full_catalog: bool,
) -> dict:
    totals = {"auc": 0.0, "mrr": 0.0, "ndcg@5": 0.0, "ndcg@10": 0.0}
    full_totals = {"recall@10": 0.0, "ndcg@10": 0.0}
    all_items = None
    if full_catalog:
        item_ids = torch.arange(
            model.item_encoder.content_embeddings.shape[0]
            if model.item_encoder.content_embeddings is not None
            else model.item_encoder.id_embedding.num_embeddings,
            device=device,
        )
        with torch.inference_mode(), torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            all_items = model.item_encoder(item_ids).float()
    completed = 0
    started = time.time()
    for offset in range(0, len(rows), batch_size):
        batch = rows[offset : offset + batch_size]
        users = user_vectors(model, batch, device)
        for index, row in enumerate(batch):
            ids = torch.tensor(row.candidates, dtype=torch.long, device=device)
            with torch.inference_mode():
                vectors = model.item_encoder(ids).float()
                scores = torch.mv(vectors, users[index]).cpu().numpy()
            result = impression_metrics(np.asarray(row.labels), scores)
            for key in totals:
                totals[key] += result[key]
        if full_catalog:
            with torch.inference_mode():
                scores = users @ all_items.T
                scores[:, 0] = -torch.inf
                for index, row in enumerate(batch):
                    scores[index, torch.tensor(row.history, dtype=torch.long, device=device)] = -torch.inf
                top10 = scores.topk(10, dim=1).indices.cpu().numpy()
            for row, predicted in zip(batch, top10):
                positives = {item for item, label in zip(row.candidates, row.labels) if label}
                hits = np.asarray([item in positives for item in predicted], dtype=np.float64)
                full_totals["recall@10"] += hits.sum() / len(positives)
                ideal = np.ones(min(10, len(positives)), dtype=np.float64)
                full_totals["ndcg@10"] += dcg(hits, 10) / dcg(ideal, 10)
        completed += len(batch)
        if completed % (batch_size * 20) == 0 or completed == len(rows):
            print(
                f"evaluated {completed:,}/{len(rows):,} impressions "
                f"({time.time() - started:.1f}s)",
                flush=True,
            )
    result = {
        "impressions": len(rows),
        "impression_ranking": {key: value / len(rows) for key, value in totals.items()},
    }
    if full_catalog:
        result["full_catalog"] = {
            key: value / len(rows) for key, value in full_totals.items()
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--limit", type=int, help="evaluate first N valid impressions")
    parser.add_argument(
        "--protocol", choices=["impression", "full", "both"], default="both"
    )
    parser.add_argument("--partition", choices=["all", "calibration", "test"], default="all")
    parser.add_argument("--calibration-fraction", type=float, default=0.2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    device = torch.device(args.device)
    model, checkpoint = load_model(args.checkpoint, device)
    vocab = json.loads(
        (ROOT / "data" / "processed" / "item_vocab.json").read_text(encoding="utf-8")
    )
    behavior_path = (
        ROOT / "data" / "mind" / "MINDsmall_dev" / "behaviors.tsv"
    )
    if not behavior_path.is_file():
        behavior_path = behavior_path.parent / "MINDsmall_dev" / "behaviors.tsv"
    rows = read_impressions(behavior_path, vocab, args.limit)
    if not rows:
        raise RuntimeError("no evaluable dev impressions found")
    result = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": checkpoint["epoch"],
        "variant": checkpoint["config"]["variant"],
        "protocol": args.protocol,
        "partition": args.partition,
    }
    result.update(
        evaluate(
            model, rows, device, args.batch_size,
            full_catalog=args.protocol in {"full", "both"},
        )
    )
    output = args.output or args.checkpoint.parent / "evaluation.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"saved: {output}")


if __name__ == "__main__":
    main()







