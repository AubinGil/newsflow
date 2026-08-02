"""Benchmark exact and HNSW FAISS retrieval for trained NewsFlow vectors."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import faiss
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "eval"))
from evaluate import load_model, read_impressions, user_vectors  # noqa: E402


def behavior_path() -> Path:
    root = ROOT / "data" / "mind" / "MINDsmall_dev"
    flat = root / "behaviors.tsv"
    return flat if flat.is_file() else root / "MINDsmall_dev" / "behaviors.tsv"


def timed_search(index, queries: np.ndarray, k: int, repeats: int) -> tuple[np.ndarray, float]:
    index.search(queries[: min(32, len(queries))], k)  # warmup
    best = float("inf")
    result = None
    for _ in range(repeats):
        started = time.perf_counter()
        _, neighbors = index.search(queries, k)
        elapsed = time.perf_counter() - started
        if elapsed < best:
            best, result = elapsed, neighbors
    return result, best


def overlap_at_k(exact: np.ndarray, approximate: np.ndarray) -> float:
    return float(np.mean([
        len(set(expected).intersection(found)) / exact.shape[1]
        for expected, found in zip(exact, approximate)
    ]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--queries", type=int, default=5000)
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--hnsw-m", type=int, default=32)
    parser.add_argument("--ef-construction", type=int, default=200)
    parser.add_argument("--ef-search", type=int, nargs="+", default=[16, 32, 64, 128, 256])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    device = torch.device(args.device)
    model, checkpoint = load_model(args.checkpoint, device)
    vocab = json.loads(
        (ROOT / "data" / "processed" / "item_vocab.json").read_text(encoding="utf-8")
    )
    impressions = read_impressions(behavior_path(), vocab, None)
    impressions.sort(key=lambda row: row.timestamp)
    impressions = impressions[int(len(impressions) * 0.2):][: args.queries]
    query_batches = []
    for offset in range(0, len(impressions), 512):
        query_batches.append(
            user_vectors(model, impressions[offset:offset + 512], device).cpu().numpy()
        )
    queries = np.ascontiguousarray(np.concatenate(query_batches).astype(np.float32))

    item_count = checkpoint["num_items"]
    item_ids = torch.arange(1, item_count + 1, device=device)
    item_batches = []
    with torch.inference_mode():
        for ids in item_ids.split(4096):
            item_batches.append(model.item_encoder(ids).float().cpu().numpy())
    items = np.ascontiguousarray(np.concatenate(item_batches).astype(np.float32))
    dimension = items.shape[1]

    flat = faiss.IndexFlatIP(dimension)
    flat.add(items)
    exact, exact_seconds = timed_search(flat, queries, args.k, args.repeats)

    hnsw = faiss.IndexHNSWFlat(dimension, args.hnsw_m, faiss.METRIC_INNER_PRODUCT)
    hnsw.hnsw.efConstruction = args.ef_construction
    build_started = time.perf_counter()
    hnsw.add(items)
    build_seconds = time.perf_counter() - build_started
    results = []
    for ef in args.ef_search:
        hnsw.hnsw.efSearch = ef
        approximate, seconds = timed_search(hnsw, queries, args.k, args.repeats)
        results.append({
            "ef_search": ef,
            "ann_recall@k": overlap_at_k(exact, approximate),
            "seconds": seconds,
            "queries_per_second": len(queries) / seconds,
            "milliseconds_per_query": 1000 * seconds / len(queries),
            "speedup_vs_flat": exact_seconds / seconds,
        })

    index_path = ROOT / "data" / "processed" / "faiss_hnsw.index"
    faiss.write_index(hnsw, str(index_path))
    output = args.output or ROOT / "runs" / "faiss-benchmark.json"
    report = {
        "checkpoint": str(args.checkpoint),
        "articles": len(items),
        "dimensions": dimension,
        "queries": len(queries),
        "top_k": args.k,
        "metric": "inner_product",
        "flat": {
            "seconds": exact_seconds,
            "queries_per_second": len(queries) / exact_seconds,
            "milliseconds_per_query": 1000 * exact_seconds / len(queries),
        },
        "hnsw": {
            "m": args.hnsw_m,
            "ef_construction": args.ef_construction,
            "build_seconds": build_seconds,
            "index_bytes": index_path.stat().st_size,
            "sweep": results,
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"index: {index_path}")
    print(f"report: {output}")


if __name__ == "__main__":
    main()


