"""Embed the MIND catalog through the local Nemotron embedding service."""
from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .embed_articles import article_text
except ImportError:  # direct script execution
    from embed_articles import article_text

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_URL = "http://127.0.0.1:8093/embed"


def request_embeddings(url: str, texts: list[str], timeout: int,
                       input_type: str = "passage") -> tuple[np.ndarray, str]:
    payload = json.dumps({"texts": texts, "input_type": input_type}).encode("utf-8")
    request = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        result = json.load(response)
    values = np.asarray(result["embeddings"], dtype=np.float32)
    if values.ndim != 2 or values.shape[0] != len(texts):
        raise RuntimeError(f"unexpected service response shape: {values.shape}")
    return values, str(result.get("model", "unknown"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--articles", type=Path, default=ROOT / "data" / "processed" / "articles.parquet")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "processed" / "article_embs_nemotron3.npz")
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    articles = pd.read_parquet(args.articles).sort_values("item_id")
    if args.limit is not None:
        articles = articles.head(args.limit)
    texts = [article_text(row.title, row.abstract) for row in articles.itertuples()]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix(".partial.npy")
    progress_path = args.output.with_suffix(".progress.json")

    start = 0
    model_name = "unknown"
    matrix = None
    if partial.exists() and progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if progress.get("articles") != len(articles):
            raise RuntimeError("partial output belongs to a different article set; remove it before retrying")
        start = int(progress["completed"])
        model_name = progress.get("model", model_name)
        matrix = np.lib.format.open_memmap(partial, mode="r+")

    started = time.perf_counter()
    for offset in range(start, len(texts), args.batch_size):
        batch = texts[offset:offset + args.batch_size]
        try:
            vectors, model_name = request_embeddings(args.url, batch, args.timeout)
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Nemotron embed service unavailable at {args.url}: {exc}") from exc
        if matrix is None:
            matrix = np.lib.format.open_memmap(
                partial, mode="w+", dtype=np.float32, shape=(len(texts), vectors.shape[1])
            )
        if vectors.shape[1] != matrix.shape[1]:
            raise RuntimeError(f"embedding dimension changed: {vectors.shape[1]} != {matrix.shape[1]}")
        end = offset + len(batch)
        matrix[offset:end] = vectors
        matrix.flush()
        progress_path.write_text(json.dumps({
            "articles": len(articles), "completed": end, "dimensions": matrix.shape[1],
            "model": model_name,
        }, indent=2) + "\n", encoding="utf-8")
        elapsed = time.perf_counter() - started
        rate = (end - start) / elapsed if elapsed else 0.0
        eta = (len(texts) - end) / rate if rate else 0.0
        print(f"embedded {end:,}/{len(texts):,} ({rate:.1f}/s, ETA {eta/60:.1f} min)", flush=True)

    embeddings = np.asarray(matrix)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / np.maximum(norms, 1e-12)
    np.savez_compressed(
        args.output,
        article_ids=articles.news_id.to_numpy(dtype=str),
        item_ids=articles.item_id.to_numpy(dtype=np.int64),
        embeddings=embeddings.astype(np.float32),
        model=np.asarray(model_name),
        normalized=np.asarray(True),
    )
    metadata = {"model": model_name, "articles": len(articles), "dimensions": embeddings.shape[1],
                "normalized": True, "output": str(args.output)}
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    del matrix
    partial.unlink()
    progress_path.unlink()
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
