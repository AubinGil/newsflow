"""Run the pre-registered abstract-query search benchmark."""
from __future__ import annotations
import argparse, json, re, statistics, time, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TOKENS = re.compile(r"[a-z0-9]+")

def lexical(query: str, articles: pd.DataFrame, k: int = 10) -> list[int]:
    tokens, scored = set(TOKENS.findall(query)), []
    for row in articles.itertuples():
        title, abstract = str(row.title).lower(), "" if pd.isna(row.abstract) else str(row.abstract).lower()
        title_tokens, abstract_tokens = set(TOKENS.findall(title)), set(TOKENS.findall(abstract))
        overlap = 4*len(tokens & title_tokens) + len(tokens & abstract_tokens)
        if overlap: scored.append((overlap/len(tokens)+2*len(tokens&title_tokens)/max(len(title_tokens),1), int(row.item_id)))
    return [item for _, item in sorted(scored, key=lambda pair:(-pair[0],pair[1]))[:k]]

def summarize(ranks: list[int | None], latencies: list[float]) -> dict:
    return {"recall@10":sum(rank is not None and rank <= 10 for rank in ranks)/len(ranks),
            "mrr":sum(0 if rank is None else 1/rank for rank in ranks)/len(ranks),
            "median_ms":statistics.median(latencies),
            "p95_ms":float(np.percentile(latencies,95))}

def rerank(query, documents, scores, url):
    payload=json.dumps({"model":"nvidia/llama-nemotron-rerank-1b-v2",
                        "query":query,"documents":documents}).encode()
    request=urllib.request.Request(url,data=payload,headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(request,timeout=300) as response: result=json.load(response)
    cross=np.full(len(documents),-30.0)
    for row in result["results"]: cross[row["index"]]=np.log(max(row["relevance_score"],1e-12))
    z=lambda x:(x-x.mean())/max(x.std(),1e-6)
    return np.argsort(-(0.2*z(scores.astype(float))+0.8*z(cross)))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerank-url")
    parser.add_argument("--output",type=Path,default=ROOT/"runs/search-benchmark-test.json")
    parser.add_argument("--rerank-only",action="store_true")
    args=parser.parse_args()
    articles=pd.read_parquet(ROOT/"data/processed/articles.parquet").sort_values("item_id")
    manifest=json.loads((ROOT/"runs/search-benchmark-queries.json").read_text())
    queries=manifest["evaluation"]
    cache_path=ROOT/"runs/search-benchmark-candidates.npz"
    if args.rerank_only:
        search=None
    else:
        from src.search.search import SemanticSearch
        search=SemanticSearch(ROOT/"data/processed/article_embs_nemotron3.npz",
                              rerank_url=args.rerank_url)
    texts={int(r.item_id):f"{r.title}. {r.abstract}" for r in articles.itertuples()}
    results={name:([],[]) for name in ["lexical","nemotron","nemotron_rerank"]}
    cached_ids=[]; cached_scores=[]
    if args.rerank_only:
        cached=np.load(cache_path); all_ids,all_scores=cached["ids"],cached["scores"]
        retrieval_ms=cached["retrieval_ms"]
        prior=json.loads(args.output.read_text())["arms"]
    for query_index,row in enumerate(queries):
        if args.rerank_only:
            candidates,scores=all_ids[query_index],all_scores[query_index]
        else:
            started=time.perf_counter(); ids=lexical(row["query"],articles)
            results["lexical"][1].append(1000*(time.perf_counter()-started))
            results["lexical"][0].append(ids.index(row["item_id"])+1 if row["item_id"] in ids else None)
            started=time.perf_counter(); candidates,scores=search.retrieve(row["query"],20)
            results["nemotron"][1].append(1000*(time.perf_counter()-started))
            top=candidates[:10].tolist()
            results["nemotron"][0].append(top.index(row["item_id"])+1 if row["item_id"] in top else None)
            cached_ids.append(candidates); cached_scores.append(scores)
        if args.rerank_url:
            started=time.perf_counter()
            order=rerank(row["query"],[texts[int(item)] for item in candidates],scores,args.rerank_url)
            top=candidates[order[:10]].tolist()
            elapsed=1000*(time.perf_counter()-started)
            results["nemotron_rerank"][1].append(
                elapsed + (float(retrieval_ms[query_index]) if args.rerank_only
                           else results["nemotron"][1][-1]))
            results["nemotron_rerank"][0].append(top.index(row["item_id"])+1 if row["item_id"] in top else None)
    if not args.rerank_only:
        np.savez_compressed(cache_path,ids=np.asarray(cached_ids),scores=np.asarray(cached_scores),
                            retrieval_ms=np.asarray(results["nemotron"][1]))
    arms={name:summarize(*values) for name,values in results.items() if values[0]}
    if args.rerank_only: arms={**prior,**arms}
    report={"protocol":"SEARCH_BENCHMARK.md","queries":50,"arms":arms}
    args.output.write_text(json.dumps(report,indent=2)+"\n"); print(json.dumps(report,indent=2))
if __name__=="__main__": main()
