"""Prepare MIND-small metadata and chronological click sequences."""
import argparse,json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]; COLS="news_id category subcategory title abstract url title_entities abstract_entities".split(); DIRS={"train":"MINDsmall_train","dev":"MINDsmall_dev"}
def read_news(p,s):
 d=pd.read_csv(p,sep="\t",names=COLS,dtype=str,keep_default_na=False,quoting=3); d["source_split"]=s; return d
def read_behaviors(p):
 out=[]
 with p.open(encoding="utf-8") as f:
  for n,line in enumerate(f,1):
   x=line.rstrip("\r\n").split("\t")
   if len(x)!=5: raise ValueError(f"{p}:{n}: expected 5 fields")
   iid,uid,t,h,imps=x; clicks=[]
   for imp in imps.split():
    item,sep,label=imp.rpartition("-")
    if not sep or label not in ("0","1"): raise ValueError(f"bad impression {imp!r}")
    if label=="1": clicks.append(item)
   out.append((uid,datetime.strptime(t,"%m/%d/%Y %I:%M:%S %p"),iid,h.split(),clicks))
 return out
def build_sequences(rows,vocab):
 users=defaultdict(list)
 for r in rows: users[r[0]].append(r)
 out=[]
 for uid,events in sorted(users.items()):
  events.sort(key=lambda x:(x[1],x[2])); ids=list(events[0][3]) # repeated MIND history: once
  for e in events: ids.extend(e[4])
  missing=set(ids)-vocab.keys()
  if missing: raise ValueError(f"articles absent from news.tsv: {sorted(missing)[:5]}")
  out.append((uid,ids,[vocab[x] for x in ids],len(events[0][3]),sum(len(x[4]) for x in events),len(ids)))
 return pd.DataFrame(out,columns="user_id article_ids item_ids history_length impression_clicks sequence_length".split())
def prepare(input_dir,output_dir):
 paths={s:input_dir/d for s,d in DIRS.items()}
 # Some mirrors wrap each archive in a same-named top-level directory.
 paths={s:(p/DIRS[s] if (p/DIRS[s]/"news.tsv").is_file() else p) for s,p in paths.items()}
 required=[paths[s]/f for s in DIRS for f in ("news.tsv","behaviors.tsv")]; missing=[str(p) for p in required if not p.is_file()]
 if missing: raise FileNotFoundError("Run download_mind.py first. Missing:\n"+"\n".join(missing))
 ns={s:read_news(paths[s]/"news.tsv",s) for s in DIRS}; tc=set(ns["train"].news_id); dc=set(ns["dev"].news_id)
 articles=pd.concat(ns.values(),ignore_index=True).drop_duplicates("news_id").sort_values("news_id").reset_index(drop=True); articles["in_train_catalog"]=articles.news_id.isin(tc); articles["in_dev_catalog"]=articles.news_id.isin(dc)
 vocab={x:i for i,x in enumerate(articles.news_id,1)}; articles.insert(0,"item_id",articles.news_id.map(vocab)) # 0 padding
 bs={s:read_behaviors(paths[s]/"behaviors.tsv") for s in DIRS}; seq={s:build_sequences(bs[s],vocab) for s in DIRS}; samples=[]
 for r in seq["train"].itertuples(index=False): samples.extend((r.user_id,p,r.item_ids[p],r.article_ids[p]) for p in range(1,len(r.item_ids)))
 samples=pd.DataFrame(samples,columns="user_id position target_item_id target_article_id".split()); train_clicked={x for r in bs["train"] for x in r[4]}; dev_events=[x for r in bs["dev"] for x in r[4]]; dev_clicked=set(dev_events); cold=dev_clicked-tc; ce=sum(x not in tc for x in dev_events); frac=lambda a,b:a/b if b else 0.0
 stats={"padding_item_id":0,"articles":{"total_union":len(articles),"train_catalog":len(tc),"dev_catalog":len(dc),"dev_only":len(dc-tc)},"users":{s:len(seq[s]) for s in DIRS},"train_samples":len(samples),"cold_start":{"definition":"dev clicks absent from train news.tsv","unique_dev_clicked_articles_absent_from_train":len(cold),"unique_dev_clicked_article_fraction":frac(len(cold),len(dev_clicked)),"dev_click_events_absent_from_train":ce,"dev_click_event_fraction":frac(ce,len(dev_events)),"unique_dev_clicked_articles_never_clicked_in_train_fraction":frac(len(dev_clicked-train_clicked),len(dev_clicked))}}
 output_dir.mkdir(parents=True,exist_ok=True); articles.to_parquet(output_dir/"articles.parquet",index=False)
 for s in DIRS: seq[s].to_parquet(output_dir/f"{s}_sequences.parquet",index=False)
 samples.to_parquet(output_dir/"train_samples.parquet",index=False); (output_dir/"item_vocab.json").write_text(json.dumps(vocab,sort_keys=True),encoding="utf-8"); (output_dir/"stats.json").write_text(json.dumps(stats,indent=2)+"\n",encoding="utf-8"); return stats
def main():
 p=argparse.ArgumentParser(); p.add_argument("--input-dir",type=Path,default=ROOT/"data"/"mind"); p.add_argument("--output-dir",type=Path,default=ROOT/"data"/"processed"); a=p.parse_args(); stats=prepare(a.input_dir,a.output_dir); print(json.dumps(stats,indent=2)); print(f"\nHeadline cold-start rate: {stats['cold_start']['unique_dev_clicked_article_fraction']:.2%}")
if __name__=="__main__": main()
