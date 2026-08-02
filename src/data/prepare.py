"""Prepare MIND-small metadata and chronological click sequences.

Reads the raw MIND `news.tsv` and `behaviors.tsv` for both splits and writes the
frozen artifacts every later phase depends on:

    articles.parquet        union catalog, one row per news_id, with item_id
    train_sequences.parquet chronological click sequence per train user
    dev_sequences.parquet   chronological click sequence per dev user
    train_samples.parquet   (user, position) next-item training targets
    item_vocab.json         news_id -> item_id, 1-based (0 is the padding id)
    stats.json              catalog, user and cold-start counts

Item ids are 1-based so that 0 can serve as the sequence padding id.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

NEWS_COLUMNS = [
    "news_id", "category", "subcategory", "title", "abstract", "url",
    "title_entities", "abstract_entities",
]
SPLIT_DIRS = {"train": "MINDsmall_train", "dev": "MINDsmall_dev"}
TIMESTAMP_FORMAT = "%m/%d/%Y %I:%M:%S %p"
PADDING_ITEM_ID = 0


class Behavior(NamedTuple):
    """One MIND impression: what the user had read, and what they clicked."""

    user_id: str
    timestamp: datetime
    impression_id: str
    history: list[str]
    clicks: list[str]


def read_news(path: Path, split: str) -> pd.DataFrame:
    """Read a MIND news.tsv.

    `quoting=3` (QUOTE_NONE) and `keep_default_na=False` matter: headlines contain
    bare quote characters, and the literal string "NA" is a valid article field.
    """
    news = pd.read_csv(
        path, sep="\t", names=NEWS_COLUMNS, dtype=str,
        keep_default_na=False, quoting=3,
    )
    news["source_split"] = split
    return news


def read_behaviors(path: Path) -> list[Behavior]:
    """Read a MIND behaviors.tsv, keeping only the clicked half of each slate."""
    behaviors = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) != 5:
                raise ValueError(f"{path}:{line_number}: expected 5 fields")
            impression_id, user_id, timestamp, history, slate = fields
            clicks = []
            for entry in slate.split():
                item, separator, label = entry.rpartition("-")
                if not separator or label not in ("0", "1"):
                    raise ValueError(f"bad impression {entry!r}")
                if label == "1":
                    clicks.append(item)
            behaviors.append(Behavior(
                user_id=user_id,
                timestamp=datetime.strptime(timestamp, TIMESTAMP_FORMAT),
                impression_id=impression_id,
                history=history.split(),
                clicks=clicks,
            ))
    return behaviors


def build_sequences(behaviors: list[Behavior], vocab: dict[str, int]) -> pd.DataFrame:
    """Fold each user's impressions into one chronological click sequence.

    MIND repeats the same history string on every row for a given user, so the
    history is taken once from the chronologically first impression and the
    clicks of every impression are appended in order.
    """
    by_user: dict[str, list[Behavior]] = defaultdict(list)
    for behavior in behaviors:
        by_user[behavior.user_id].append(behavior)

    rows = []
    for user_id, events in sorted(by_user.items()):
        events.sort(key=lambda event: (event.timestamp, event.impression_id))
        article_ids = list(events[0].history)
        for event in events:
            article_ids.extend(event.clicks)
        missing = set(article_ids) - vocab.keys()
        if missing:
            raise ValueError(f"articles absent from news.tsv: {sorted(missing)[:5]}")
        rows.append((
            user_id,
            article_ids,
            [vocab[article_id] for article_id in article_ids],
            len(events[0].history),
            sum(len(event.clicks) for event in events),
            len(article_ids),
        ))
    return pd.DataFrame(rows, columns=[
        "user_id", "article_ids", "item_ids",
        "history_length", "impression_clicks", "sequence_length",
    ])


def build_training_samples(sequences: pd.DataFrame) -> pd.DataFrame:
    """Expand each sequence into next-item targets at every position after the first."""
    samples = [
        (row.user_id, position, row.item_ids[position], row.article_ids[position])
        for row in sequences.itertuples(index=False)
        for position in range(1, len(row.item_ids))
    ]
    return pd.DataFrame(
        samples, columns=["user_id", "position", "target_item_id", "target_article_id"]
    )


def resolve_split_dirs(input_dir: Path) -> dict[str, Path]:
    """Locate each split, tolerating mirrors that nest a same-named directory."""
    resolved = {}
    for split, directory in SPLIT_DIRS.items():
        path = input_dir / directory
        nested = path / directory
        resolved[split] = nested if (nested / "news.tsv").is_file() else path
    return resolved


def build_catalog(news: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, dict[str, int]]:
    """Union both splits into one deduplicated catalog and assign 1-based item ids."""
    train_catalog = set(news["train"].news_id)
    dev_catalog = set(news["dev"].news_id)
    articles = (
        pd.concat(news.values(), ignore_index=True)
        .drop_duplicates("news_id")
        .sort_values("news_id")
        .reset_index(drop=True)
    )
    articles["in_train_catalog"] = articles.news_id.isin(train_catalog)
    articles["in_dev_catalog"] = articles.news_id.isin(dev_catalog)
    vocab = {news_id: index for index, news_id in enumerate(articles.news_id, 1)}
    articles.insert(0, "item_id", articles.news_id.map(vocab))
    return articles, vocab


def cold_start_stats(
    behaviors: dict[str, list[Behavior]], train_catalog: set[str]
) -> dict:
    """Measure how much of dev traffic points at articles the train catalog never saw."""
    train_clicked = {item for row in behaviors["train"] for item in row.clicks}
    dev_events = [item for row in behaviors["dev"] for item in row.clicks]
    dev_clicked = set(dev_events)
    absent_unique = dev_clicked - train_catalog
    absent_events = sum(item not in train_catalog for item in dev_events)

    def fraction(numerator: int, denominator: int) -> float:
        return numerator / denominator if denominator else 0.0

    return {
        "definition": "dev clicks absent from train news.tsv",
        "unique_dev_clicked_articles_absent_from_train": len(absent_unique),
        "unique_dev_clicked_article_fraction": fraction(len(absent_unique), len(dev_clicked)),
        "dev_click_events_absent_from_train": absent_events,
        "dev_click_event_fraction": fraction(absent_events, len(dev_events)),
        "unique_dev_clicked_articles_never_clicked_in_train_fraction": fraction(
            len(dev_clicked - train_clicked), len(dev_clicked)
        ),
    }


def prepare(input_dir: Path, output_dir: Path) -> dict:
    paths = resolve_split_dirs(input_dir)
    required = [paths[split] / name
                for split in SPLIT_DIRS
                for name in ("news.tsv", "behaviors.tsv")]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Run download_mind.py first. Missing:\n" + "\n".join(missing))

    news = {split: read_news(paths[split] / "news.tsv", split) for split in SPLIT_DIRS}
    articles, vocab = build_catalog(news)
    behaviors = {split: read_behaviors(paths[split] / "behaviors.tsv") for split in SPLIT_DIRS}
    sequences = {split: build_sequences(behaviors[split], vocab) for split in SPLIT_DIRS}
    samples = build_training_samples(sequences["train"])

    train_catalog = set(news["train"].news_id)
    dev_catalog = set(news["dev"].news_id)
    stats = {
        "padding_item_id": PADDING_ITEM_ID,
        "articles": {
            "total_union": len(articles),
            "train_catalog": len(train_catalog),
            "dev_catalog": len(dev_catalog),
            "dev_only": len(dev_catalog - train_catalog),
        },
        "users": {split: len(sequences[split]) for split in SPLIT_DIRS},
        "train_samples": len(samples),
        "cold_start": cold_start_stats(behaviors, train_catalog),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    articles.to_parquet(output_dir / "articles.parquet", index=False)
    for split in SPLIT_DIRS:
        sequences[split].to_parquet(output_dir / f"{split}_sequences.parquet", index=False)
    samples.to_parquet(output_dir / "train_samples.parquet", index=False)
    (output_dir / "item_vocab.json").write_text(
        json.dumps(vocab, sort_keys=True), encoding="utf-8"
    )
    (output_dir / "stats.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8"
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "data" / "mind")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "processed")
    args = parser.parse_args()
    stats = prepare(args.input_dir, args.output_dir)
    print(json.dumps(stats, indent=2))
    print(
        "\nHeadline cold-start rate: "
        f"{stats['cold_start']['unique_dev_clicked_article_fraction']:.2%}"
    )


if __name__ == "__main__":
    main()
