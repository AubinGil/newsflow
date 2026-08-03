"""Fetch RSS summaries and maintain an embedded live-news sidecar catalog."""
from __future__ import annotations

import argparse, hashlib, json, os, tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
import numpy as np
import requests
from src.data.embed_articles import article_text
from src.data.embed_articles_nemotron import DEFAULT_URL, request_embeddings
from src.nlp.cluster_stories import cluster_records

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FEEDS = (
    "https://feeds.bbci.co.uk/news/rss.xml",
    "https://www.cbc.ca/cmlink/rss-topstories",
    "https://feeds.npr.org/1001/rss.xml",
    "https://www.theguardian.com/world/rss",
    "https://www.aljazeera.com/xml/rss/all.xml",
    "https://rss.dw.com/rdf/rss-en-all",
    "https://www.abc.net.au/news/feed/51120/rss.xml",
    "https://feeds.arstechnica.com/arstechnica/index",
    "https://www.nasa.gov/news-release/feed/",
    "https://www.who.int/rss-feeds/news-english.xml",
)

def canonical_url(value: str) -> str:
    p = urlsplit(value.strip())
    return urlunsplit((p.scheme.lower(), p.netloc.lower(), p.path.rstrip("/"), p.query, ""))

def live_news_id(url: str) -> str:
    return "LIVE-" + hashlib.sha256(canonical_url(url).encode()).hexdigest()[:16]

def assign_item_ids(records: list[dict], frozen_max: int, existing: dict[str, dict]) -> list[dict]:
    next_id = max([frozen_max, *(int(r["item_id"]) for r in existing.values())]) + 1
    output = []
    for record in records:
        row, previous = dict(record), existing.get(record["news_id"])
        row["item_id"] = int(previous["item_id"]) if previous else next_id
        next_id += previous is None
        output.append(row)
    return output

def atomic_write(path: Path, writer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=path.parent, suffix=path.suffix)
    os.close(handle)
    try:
        writer(Path(name))
        os.replace(name, path)
    finally:
        if os.path.exists(name): os.unlink(name)

def fetch_entries(urls: list[str], now: datetime | None = None) -> list[dict]:
    import feedparser
    from trafilatura import html2txt
    found, seen_at = {}, (now or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat()
    for feed_url in urls:
        try:
            response = requests.get(
                feed_url, timeout=20,
                headers={"User-Agent": "Newsflow/1.0 (local news research demo)"},
            )
            response.raise_for_status()
            feed = feedparser.parse(response.content)
        except requests.RequestException as exc:
            print(f"warning: {feed_url}: {exc}", flush=True)
            continue
        if getattr(feed, "bozo", False) and not feed.entries:
            print(f"warning: {feed_url}: {feed.bozo_exception}", flush=True)
            continue
        source = str(getattr(feed.feed, "title", urlsplit(feed_url).netloc))
        for entry in feed.entries:
            url, title = canonical_url(str(entry.get("link", ""))), str(entry.get("title", "")).strip()
            if not url or not title: continue
            news_id = live_news_id(url)
            found[news_id] = {"news_id": news_id, "title": title,
                "abstract": (html2txt(str(entry.get("summary", ""))) or "").strip(),
                "url": url, "source": source, "category": "live", "subcategory": source,
                "first_seen": seen_at}
    return list(found.values())

def retain_recent(rows: list[dict], now: datetime, retention_hours: float) -> tuple[list[dict], int]:
    cutoff = now.astimezone(timezone.utc) - timedelta(hours=retention_hours)
    retained = [row for row in rows if datetime.fromisoformat(row["first_seen"]) >= cutoff]
    return retained, len(rows) - len(retained)

def update_catalog(records: list[dict], catalog: Path, embeddings: Path,
                   frozen_max: int, embed_url: str, timeout: int,
                   retention_hours: float = 48, now: datetime | None = None) -> dict:
    if not records and not catalog.is_file():
        raise RuntimeError("no RSS entries were fetched; live catalog was not changed")
    old = json.loads(catalog.read_text(encoding="utf-8")) if catalog.is_file() else []
    existing, merged = {r["news_id"]: r for r in old}, {r["news_id"]: r for r in old}
    for row in assign_item_ids(records, frozen_max, existing):
        if row["news_id"] in existing: row["first_seen"] = existing[row["news_id"]]["first_seen"]
        merged[row["news_id"]] = row
    rows, pruned = retain_recent(list(merged.values()), now or datetime.now(timezone.utc), retention_hours)
    rows.sort(key=lambda r: r["item_id"])
    vectors, model = {}, "unknown"
    if embeddings.is_file():
        with np.load(embeddings, allow_pickle=False) as data:
            vectors = dict(zip(data["article_ids"].astype(str), data["embeddings"]))
            model = str(data["model"])
    missing = [r for r in rows if r["news_id"] not in vectors]
    if missing:
        batches = []
        for offset in range(0, len(missing), 32):
            batch = missing[offset:offset+32]
            values, model = request_embeddings(
                embed_url, [article_text(r["title"], r["abstract"]) for r in batch], timeout
            )
            batches.append(values)
            print(f"embedded {min(offset+32, len(missing))}/{len(missing)} live stories", flush=True)
        values = np.concatenate(batches)
        values /= np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)
        vectors.update(zip((r["news_id"] for r in missing), values))
    matrix = np.asarray([vectors[r["news_id"]] for r in rows], dtype=np.float32)
    rows = cluster_records(rows, matrix)
    atomic_write(embeddings, lambda p: np.savez_compressed(p, article_ids=np.asarray([r["news_id"] for r in rows]),
        item_ids=np.asarray([r["item_id"] for r in rows]), embeddings=matrix, model=np.asarray(model), normalized=True))
    atomic_write(catalog, lambda p: p.write_text(json.dumps(rows, indent=2, ensure_ascii=False)+"\n", encoding="utf-8"))
    sources = sorted({row["source"] for row in rows})
    return {"status": "ok", "fetched": len(records), "added": len(missing), "pruned": pruned,
            "catalog_size": len(rows), "sources": sources, "source_count": len(sources),
            "retention_hours": retention_hours, "model": model,
            "generated_at": (now or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat()}

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feed", action="append")
    parser.add_argument("--catalog", type=Path, default=ROOT/"data/live/articles.json")
    parser.add_argument("--embeddings", type=Path, default=ROOT/"data/live/embeddings.npz")
    parser.add_argument("--vocab", type=Path, default=ROOT/"data/processed/item_vocab.json")
    parser.add_argument("--embed-url", default=DEFAULT_URL)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--retention-hours", type=float, default=48)
    parser.add_argument("--report", type=Path, default=ROOT/"runs/live-ingest-smoke.json")
    args = parser.parse_args()
    vocab = json.loads(args.vocab.read_text(encoding="utf-8"))
    report = update_catalog(fetch_entries(args.feed or list(DEFAULT_FEEDS)), args.catalog, args.embeddings,
                            max(map(int, vocab.values())), args.embed_url, args.timeout, args.retention_hours)
    atomic_write(args.report, lambda p: p.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8"))
    print(json.dumps(report, indent=2))

if __name__ == "__main__": main()
