"""Freeze non-copying paraphrase queries before running the search benchmark."""
from __future__ import annotations
import hashlib, json, re, urllib.request
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
TOKENS=re.compile(r"[a-z0-9]+")
PROMPT=("Write one plausible 5 to 12 word web search query for this news story. "
        "Paraphrase it; do not copy any three consecutive words. Output only the query.\n\n")

def trigrams(text):
    words=TOKENS.findall(text.casefold())
    return {tuple(words[i:i+3]) for i in range(len(words)-2)}

def generate(text, model="llama3.2"):
    payload=json.dumps({"model":model,"prompt":PROMPT+text,"stream":False,
                        "options":{"temperature":0,"seed":42}}).encode()
    request=urllib.request.Request("http://127.0.0.1:11434/api/generate",data=payload,
                                   headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(request,timeout=300) as response:
        return json.load(response)["response"].strip().strip('"')

def main():
    articles=pd.read_parquet(ROOT/"data/processed/articles.parquet").sort_values("item_id")
    eligible=[r for r in articles.itertuples() if not pd.isna(r.abstract) and len(str(r.abstract))>=80]
    eligible.sort(key=lambda r:hashlib.sha256(str(r.news_id).encode()).hexdigest())
    rows=[]
    for row in eligible:
        source=f"{row.title}. {row.abstract}"
        query=generate(source)
        words=TOKENS.findall(query)
        if not 5 <= len(words) <= 12 or trigrams(query) & trigrams(source):
            continue
        rows.append({"item_id":int(row.item_id),"news_id":str(row.news_id),"query":query})
        print(f"generated {len(rows)}/75",flush=True)
        if len(rows)==75: break
    if len(rows)<75: raise RuntimeError(f"only {len(rows)} valid paraphrases generated")
    output={"protocol":"SEARCH_BENCHMARK.md","generator":"llama3.2","temperature":0,"seed":42,
            "prompt":PROMPT,"calibration":rows[:25],"evaluation":rows[25:]}
    (ROOT/"runs/search-benchmark-queries.json").write_text(json.dumps(output,indent=2)+"\n")
if __name__=="__main__": main()
