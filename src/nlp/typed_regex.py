"""Typed regex extraction for the span types MIND's reference does not cover.

This is deliberately **not** an NER arm and is not comparable to the model arms.
Regex will not find people, organizations or locations, so an entity-detection arm
built on it would post recall near zero and prove nothing. What regex does own is
dense in news text and largely absent from MIND's Wikidata-linked reference: money,
percentages, dates, times, scores, URLs and stock tickers.

Scoring these against MIND spans would therefore report failure where there is none.
The output is a typed coverage count plus an audit sample for manual precision.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import pandas as pd

from src.nlp.extract_entities import repo_relative

ROOT = Path(__file__).resolve().parents[2]

MONTHS = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)

# Ordered: the first pattern to claim a character owns it, so $5 is money before the
# ticker pattern can look at it.
PATTERNS: tuple[tuple[str, re.Pattern], ...] = (
    ("url", re.compile(r"https?://[^\s<>\"]+|\bwww\.[^\s<>\"]+", re.IGNORECASE)),
    ("money", re.compile(
        r"[$€£]\s?\d[\d,]*(?:\.\d+)?(?:\s?(?:million|billion|trillion|bn|m|k))?\b"
        r"|\b\d[\d,]*(?:\.\d+)?\s?(?:million|billion|trillion)?\s?"
        r"(?:dollars|euros|pounds|cents)\b",
        re.IGNORECASE,
    )),
    # The word boundary has to sit inside the alternation: `%` is not a word
    # character, so a trailing \b after it can never match and would silently drop
    # every "12%" while leaving "12 percent" working.
    ("percent", re.compile(
        r"\b\d+(?:\.\d+)?\s?(?:%|percent\b|percentage points?\b)", re.IGNORECASE
    )),
    ("time", re.compile(
        r"\b\d{1,2}:\d{2}(?::\d{2})?\s?(?:[ap]\.?m\.?)?(?:\s?(?:ET|EST|EDT|PT|PST|PDT|GMT|UTC))?\b"
        r"|\b\d{1,2}\s?(?:[ap]\.m\.|[ap]m)\b",
        re.IGNORECASE,
    )),
    ("date", re.compile(
        rf"\b{MONTHS}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,\s?\d{{4}})?\b"
        rf"|\b\d{{1,2}}\s+{MONTHS}\.?\s+\d{{4}}\b"
        r"|\b\d{4}-\d{2}-\d{2}\b"
        r"|\b\d{1,2}/\d{1,2}/\d{2,4}\b"
        r"|\b(?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day\b",
        re.IGNORECASE,
    )),
    ("ticker", re.compile(r"\$[A-Z]{1,5}\b")),
    ("score", re.compile(r"\b\d{1,3}\s?[-–]\s?\d{1,3}\b")),
)

# The company -> ticker map is the half of ticker detection regex cannot do alone.
COMPANY_TICKERS = {
    "Apple": "AAPL", "Microsoft": "MSFT", "Amazon": "AMZN", "Alphabet": "GOOGL",
    "Google": "GOOGL", "Facebook": "FB", "Tesla": "TSLA", "Netflix": "NFLX",
    "Walmart": "WMT", "Disney": "DIS", "Boeing": "BA", "Ford": "F",
    "General Motors": "GM", "Nike": "NKE", "Starbucks": "SBUX", "Uber": "UBER",
    "Lyft": "LYFT", "Twitter": "TWTR", "Intel": "INTC", "IBM": "IBM",
    "Nvidia": "NVDA", "JPMorgan": "JPM", "Goldman Sachs": "GS", "Exxon": "XOM",
    "Chevron": "CVX", "Target": "TGT", "Costco": "COST", "Coca-Cola": "KO",
    "PepsiCo": "PEP", "McDonald's": "MCD", "Verizon": "VZ", "AT&T": "T",
}
COMPANY_PATTERN = re.compile(
    r"\b(?:" + "|".join(re.escape(name) for name in sorted(COMPANY_TICKERS, key=len, reverse=True))
    + r")\b"
)


def extract(text: str) -> list[dict]:
    """First-claim-wins extraction across the typed patterns."""
    if not text:
        return []
    spans: list[dict] = []
    claimed: set[int] = set()

    def claim(match: re.Match, type_name: str, extra: dict | None = None) -> None:
        start, end = match.span()
        if any(position in claimed for position in range(start, end)):
            return
        claimed.update(range(start, end))
        spans.append({"start": start, "end": end, "text": match.group(0), "type": type_name,
                      **(extra or {})})

    for type_name, pattern in PATTERNS:
        for match in pattern.finditer(text):
            claim(match, type_name)
    for match in COMPANY_PATTERN.finditer(text):
        claim(match, "company_ticker", {"ticker": COMPANY_TICKERS[match.group(0)]})

    return sorted(spans, key=lambda span: span["start"])


def run(articles_path: Path, report_path: Path, audit_path: Path, limit: int, seed: int) -> dict:
    articles = pd.read_parquet(articles_path).sort_values("item_id").head(limit)
    counts: dict[str, int] = {}
    articles_with_type: dict[str, set[str]] = {}
    audit_pool = []

    for row in articles.itertuples(index=False):
        for field in ("title", "abstract"):
            text = str(getattr(row, field) or "")
            for span in extract(text):
                counts[span["type"]] = counts.get(span["type"], 0) + 1
                articles_with_type.setdefault(span["type"], set()).add(str(row.news_id))
                audit_pool.append({
                    "news_id": str(row.news_id), "field": field, **span,
                    "context": text[max(0, span["start"] - 40):span["end"] + 40],
                })

    sample = random.Random(seed).sample(audit_pool, min(100, len(audit_pool)))
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(
        json.dumps(sorted(sample, key=lambda s: (s["type"], s["news_id"])), indent=2,
                   ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    report = {
        "scope": "typed extraction; NOT scored against MIND spans and NOT an NER arm",
        "reason": "MIND's reference is Wikidata-linked entities; money, percentages, "
                  "dates and scores are largely absent from it, so recall against that "
                  "reference would measure the reference, not the extractor",
        "articles": len(articles),
        "total_spans": sum(counts.values()),
        "spans_by_type": dict(sorted(counts.items(), key=lambda item: -item[1])),
        "articles_with_type": {
            key: len(value) for key, value in
            sorted(articles_with_type.items(), key=lambda item: -len(item[1]))
        },
        "audit_sample": repo_relative(audit_path),
        "audit_seed": seed,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--articles", type=Path, default=ROOT / "data/processed/articles.parquet")
    parser.add_argument("--report", type=Path, default=ROOT / "runs/typed-regex-1000.json")
    parser.add_argument("--audit", type=Path, default=ROOT / "runs/typed-regex-audit-sample.json")
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(run(args.articles, args.report, args.audit, args.limit, args.seed), indent=2))


if __name__ == "__main__":
    main()
