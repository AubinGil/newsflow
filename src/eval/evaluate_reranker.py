"""Evaluate cross-encoder reranking over fused dual-tower top-100 candidates."""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import CrossEncoder

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "eval"))
from evaluate import dcg, load_model, read_impressions, user_vectors  # noqa: E402
from evaluate_blend import behavior_path, popularity, row_standardize  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reranker", type=Path, help="local CrossEncoder model directory")
    parser.add_argument("--reranker-url", help="HTTP rerank endpoint (vLLM /rerank API)")
    parser.add_argument("--rerank-model", default="nvidia/llama-nemotron-rerank-1b-v2")
    parser.add_argument("--rerank-workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=5000)
    parser.add_argument("--retrieve-k", type=int, default=100)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--partition", choices=["calibration", "test"], default="test")
    parser.add_argument(
        "--cross-weights", type=float, nargs="+", default=[1.0],
        help="final = (1-w)*standardized retrieval score + w*standardized cross score",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--cross-batch-size", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if bool(args.reranker) == bool(args.reranker_url):
        parser.error("pass exactly one of --reranker or --reranker-url")
    if args.reranker_url and not args.output:
        parser.error("--output is required with --reranker-url")
    device = torch.device(args.device)
    retrieval, checkpoint = load_model(args.checkpoint, device)
    reranker = CrossEncoder(str(args.reranker), device=args.device) if args.reranker else None
    articles = pd.read_parquet(ROOT / "data" / "processed" / "articles.parquet").sort_values("item_id")
    vocab = json.loads((ROOT / "data" / "processed" / "item_vocab.json").read_text())
    title = [""] + articles.title.tolist()
    article_text = [""] + [
        f"{row.title}. {row.abstract}".strip() for row in articles.itertuples()
    ]
    rows = read_impressions(behavior_path("dev"), vocab, None)
    rows.sort(key=lambda row: row.timestamp)
    boundary = int(len(rows) * 0.2)
    rows = (
        rows[:boundary] if args.partition == "calibration" else rows[boundary:]
    )[:args.limit]
    pop = torch.from_numpy(popularity(vocab, 24)).to(device)
    ids = torch.arange(1, checkpoint["num_items"] + 1, device=device)
    with torch.inference_mode():
        item_vectors = torch.cat([
            retrieval.item_encoder(chunk).float() for chunk in ids.split(4096)
        ])
    baseline_recall = baseline_ndcg = recall100 = 0.0
    rerank_totals = {
        weight: {"recall@10": 0.0, "ndcg@10": 0.0} for weight in args.cross_weights
    }
    retrieval_seconds = rerank_seconds = 0.0

    for offset in range(0, len(rows), args.batch_size):
        batch = rows[offset:offset + args.batch_size]
        started = time.perf_counter()
        users = user_vectors(retrieval, batch, device)
        neural = users @ item_vectors.T
        neural = torch.cat((torch.full((len(batch), 1), -torch.inf, device=device), neural), 1)
        for index, row in enumerate(batch):
            neural[index, torch.tensor(row.history, dtype=torch.long, device=device)] = -torch.inf
        fused = (1 - args.alpha) * row_standardize(neural) + args.alpha * pop[None, :]
        top = fused.topk(args.retrieve_k, dim=1)
        candidate_ids = top.indices.cpu().numpy()
        candidate_scores = top.values.cpu().numpy()
        baseline_ids = candidate_ids[:, :10]
        retrieval_seconds += time.perf_counter() - started

        separator = " [SEP] " if reranker is not None else "; "
        user_texts, candidate_texts = [], []
        for row, candidates in zip(batch, candidate_ids):
            history_titles = [title[item] for item in row.history[-5:] if item < len(title)]
            user_texts.append(separator.join(history_titles))
            candidate_texts.append([article_text[item] for item in candidates])
        started = time.perf_counter()
        if reranker is not None:
            pairs = [
                (user_text, text)
                for user_text, texts in zip(user_texts, candidate_texts)
                for text in texts
            ]
            cross_scores = np.asarray(reranker.predict(
                pairs, batch_size=args.cross_batch_size, show_progress_bar=False
            )).reshape(len(batch), args.retrieve_k)
        else:
            def service_scores(user_text: str, texts: list[str]) -> np.ndarray:
                scores = np.zeros(len(texts), dtype=np.float64)
                if not user_text:
                    return scores
                payload = json.dumps({
                    "model": args.rerank_model, "query": user_text, "documents": texts,
                }).encode("utf-8")
                request = urllib.request.Request(
                    args.reranker_url, data=payload,
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(request, timeout=300) as response:
                    result = json.load(response)
                for entry in result["results"]:
                    scores[entry["index"]] = entry["relevance_score"]
                return scores

            with ThreadPoolExecutor(max_workers=args.rerank_workers) as pool:
                cross_scores = np.stack(
                    list(pool.map(service_scores, user_texts, candidate_texts))
                )
            # service scores are probability-like across orders of magnitude;
            # log keeps the blend from being dominated by a single spike
            cross_scores = np.log(np.maximum(cross_scores, 1e-12))

        def standardize(matrix: np.ndarray) -> np.ndarray:
            mean = matrix.mean(axis=1, keepdims=True)
            std = np.maximum(matrix.std(axis=1, keepdims=True), 1e-6)
            return (matrix - mean) / std

        retrieval_z = standardize(candidate_scores.astype(np.float64))
        cross_z = standardize(cross_scores.astype(np.float64))
        reranked_by_weight = {}
        for weight in args.cross_weights:
            blended = (1 - weight) * retrieval_z + weight * cross_z
            order = np.argsort(-blended, axis=1)[:, :10]
            reranked_by_weight[weight] = np.take_along_axis(candidate_ids, order, axis=1)
        rerank_seconds += time.perf_counter() - started

        for index, (row, candidates, base10) in enumerate(
            zip(batch, candidate_ids, baseline_ids)
        ):
            positives = {item for item, label in zip(row.candidates, row.labels) if label}
            recall100 += len(positives.intersection(candidates)) / len(positives)
            ideal = np.ones(min(10, len(positives)), dtype=np.float64)
            hits = np.asarray([item in positives for item in base10], dtype=np.float64)
            baseline_recall += hits.sum() / len(positives)
            baseline_ndcg += dcg(hits, 10) / dcg(ideal, 10)
            for weight in args.cross_weights:
                rerank10 = reranked_by_weight[weight][index]
                hits = np.asarray([item in positives for item in rerank10], dtype=np.float64)
                rerank_totals[weight]["recall@10"] += hits.sum() / len(positives)
                rerank_totals[weight]["ndcg@10"] += dcg(hits, 10) / dcg(ideal, 10)
        done = min(offset + args.batch_size, len(rows))
        if done % (args.batch_size * 10) == 0 or done == len(rows):
            print(f"evaluated {done:,}/{len(rows):,}", flush=True)

    count = len(rows)
    result = {
        "impressions": count,
        "reranker": str(args.reranker) if args.reranker
        else f"{args.rerank_model} @ {args.reranker_url} (zero-shot)",
        "partition": f"chronological_{args.partition}_first_n",
        "retrieve_k": args.retrieve_k,
        f"candidate_recall@{args.retrieve_k}": recall100 / count,
        "dual_tower_fusion": {
            "recall@10": baseline_recall / count,
            "ndcg@10": baseline_ndcg / count,
        },
        "cross_encoder_rerank": [
            {
                "cross_weight": weight,
                "recall@10": totals["recall@10"] / count,
                "ndcg@10": totals["ndcg@10"] / count,
            }
            for weight, totals in rerank_totals.items()
        ],
        "latency": {
            "retrieval_ms_per_impression": 1000 * retrieval_seconds / count,
            "rerank_ms_per_impression": 1000 * rerank_seconds / count,
        },
    }
    output = args.output or args.reranker.parent / "evaluation.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"saved: {output}")


if __name__ == "__main__":
    main()

