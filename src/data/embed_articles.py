"""Precompute frozen article-text embeddings for the MIND catalog."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


def article_text(title: str, abstract: str) -> str:
    """Join available fields without producing dangling punctuation."""
    parts = [str(value).strip() for value in (title, abstract) if str(value).strip()]
    return ". ".join(part.rstrip(".") for part in parts) + ("." if parts else "")


def embed_articles(
    articles_path: Path,
    output_path: Path,
    model_name: str = DEFAULT_MODEL,
    batch_size: int = 256,
    device: str | None = None,
    limit: int | None = None,
) -> dict:
    if not articles_path.is_file():
        raise FileNotFoundError(
            f"{articles_path} does not exist; run src/data/prepare.py first"
        )
    articles = pd.read_parquet(articles_path).sort_values("item_id")
    required = {"item_id", "news_id", "title", "abstract"}
    missing = required - set(articles.columns)
    if missing:
        raise ValueError(f"articles parquet is missing columns: {sorted(missing)}")
    if articles.item_id.duplicated().any() or articles.news_id.duplicated().any():
        raise ValueError("article and item IDs must be unique")
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be positive")
        articles = articles.head(limit)

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device=device)
    texts = [article_text(row.title, row.abstract) for row in articles.itertuples()]
    encode = getattr(model, "encode_document", model.encode)
    embeddings = encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32, copy=False)
    if embeddings.ndim != 2 or len(embeddings) != len(articles):
        raise RuntimeError(f"unexpected embedding shape {embeddings.shape}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        article_ids=articles.news_id.to_numpy(dtype=str),
        item_ids=articles.item_id.to_numpy(dtype=np.int64),
        embeddings=embeddings,
        model=np.asarray(model_name),
        normalized=np.asarray(True),
    )
    metadata = {
        "model": model_name,
        "articles": len(articles),
        "dimensions": embeddings.shape[1],
        "normalized": True,
        "dtype": str(embeddings.dtype),
        "output": str(output_path),
    }
    output_path.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--articles", type=Path, default=ROOT / "data" / "processed" / "articles.parquet")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "processed" / "article_embs.npz")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", help="e.g. cuda, cpu; defaults to auto-detection")
    parser.add_argument("--limit", type=int, help="encode only the first N articles (smoke tests)")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    metadata = embed_articles(args.articles, args.output, args.model, args.batch_size, args.device, args.limit)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
