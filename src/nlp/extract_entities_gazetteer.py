"""Match articles against a surface-form gazetteer built from the training catalog.

This arm measures how much of news mention detection is memorization. The gazetteer
holds only strings MIND already annotated on articles in the *training* catalog;
building it from the union catalog would leak the evaluation answers, so the train
flag is the boundary. Scoring is split by cold-start status, which ties entity
extraction to the 46.29% catalog churn that is the headline Phase 1 finding.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from src.nlp.extract_entities import evaluate_annotations, repo_relative, write_rows

ROOT = Path(__file__).resolve().parents[2]
TOKEN = re.compile(r"\w+|[^\w\s]")
MAX_FORM_TOKENS = 12


def surface_forms(value: object) -> list[str]:
    """Read the surface strings out of one MIND entity column."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    records = json.loads(value) if isinstance(value, str) else value
    return [
        str(surface)
        for record in records or []
        for surface in record.get("SurfaceForms") or []
        if str(surface).strip()
    ]


def build_gazetteer(articles: pd.DataFrame) -> dict[str, set[str]]:
    """Map each training surface form to the news IDs that contributed it.

    The contributor sets exist so a form an article supplied entirely by itself can
    be withheld when that same article is scored. Without that, every training
    article trivially retrieves its own annotations.
    """
    train = articles[articles["in_train_catalog"].astype(bool)]
    gazetteer: dict[str, set[str]] = {}
    for row in train.itertuples(index=False):
        for column in ("title_entities", "abstract_entities"):
            for form in surface_forms(getattr(row, column)):
                gazetteer.setdefault(form, set()).add(str(row.news_id))
    return gazetteer


def token_spans(text: str) -> list[tuple[int, int]]:
    return [match.span() for match in TOKEN.finditer(text)]


def match_spans(
    text: str,
    lookup: dict[str, str],
    max_tokens: int,
    ignore_case: bool,
    allowed=None,
) -> list[dict]:
    """Longest-first, non-overlapping left-to-right matching.

    Candidates are built from token boundaries rather than raw substring search, so
    the gazetteer cannot claim a hit inside a longer word. `allowed` rejects a form
    for this article — a withheld form falls through to shorter candidates rather
    than blocking the position.
    """
    if not text:
        return []
    tokens = token_spans(text)
    matches, index = [], 0
    while index < len(tokens):
        hit = None
        last = min(index + max_tokens, len(tokens))
        for end in range(last, index, -1):
            start_char, end_char = tokens[index][0], tokens[end - 1][1]
            candidate = text[start_char:end_char]
            form = lookup.get(candidate.lower() if ignore_case else candidate)
            if form is not None and (allowed is None or allowed(form)):
                hit = (start_char, end_char, candidate, end)
                break
        if hit is None:
            index += 1
            continue
        start_char, end_char, candidate, end = hit
        matches.append({
            "start": start_char,
            "end": end_char,
            "text": candidate,
            "label": "gazetteer",
            "score": 1.0,
        })
        index = end
    return matches


def annotate(
    articles_path: Path,
    output_path: Path,
    report_path: Path,
    limit: int | None,
    ignore_case: bool,
    leave_one_out: bool,
) -> dict:
    if not articles_path.is_file():
        raise FileNotFoundError(f"{articles_path} does not exist; run src/data/prepare.py first")
    articles = pd.read_parquet(articles_path).sort_values("item_id")
    gazetteer = build_gazetteer(articles)
    scored = articles.head(limit) if limit else articles

    max_tokens = min(
        MAX_FORM_TOKENS, max((len(token_spans(form)) for form in gazetteer), default=1)
    )
    lookup = {(form.lower() if ignore_case else form): form for form in gazetteer}
    rows = []
    withheld = 0
    for row in scored.itertuples(index=False):
        news_id = str(row.news_id)
        allowed = None
        if leave_one_out:
            def allowed(form: str, news_id: str = news_id) -> bool:
                return gazetteer[form] != {news_id}
            withheld += sum(
                1 for form in surface_forms(row.title_entities) + surface_forms(row.abstract_entities)
                if form in gazetteer and gazetteer[form] == {news_id}
            )

        record = row._asdict()
        for source, output in (
            ("title", "title_entities_gazetteer"),
            ("abstract", "abstract_entities_gazetteer"),
        ):
            spans = match_spans(
                str(getattr(row, source) or ""), lookup, max_tokens, ignore_case, allowed
            )
            record[output] = json.dumps(spans, ensure_ascii=False)
        rows.append(record)

    write_rows(rows, output_path)
    result = pd.DataFrame(rows)
    report = {
        "backend": "gazetteer",
        "model": "train-only MIND surface forms",
        "matching": "longest-first, non-overlapping, token-aligned",
        "case_sensitive": not ignore_case,
        "leave_one_out": leave_one_out,
        "gazetteer_forms": len(gazetteer),
        "gazetteer_source_articles": int(articles["in_train_catalog"].astype(bool).sum()),
        "max_form_tokens": max_tokens,
        "output": repo_relative(output_path),
        "evaluation": evaluate_annotations(result, "gazetteer"),
    }
    if leave_one_out:
        report["mean_forms_withheld_per_article"] = withheld / max(len(rows), 1)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--articles", type=Path, default=ROOT / "data/processed/articles.parquet")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "data/processed/articles_ner_gazetteer.parquet"
    )
    parser.add_argument("--report", type=Path, default=ROOT / "runs/gazetteer-ner-1000.json")
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--ignore-case", action="store_true")
    parser.add_argument(
        "--keep-own-forms", action="store_true",
        help="do not withhold forms an article contributed by itself; reports the "
             "self-leaking upper bound rather than the memorization probe",
    )
    args = parser.parse_args()
    report = annotate(
        args.articles, args.output, args.report, args.limit,
        args.ignore_case, not args.keep_own_forms,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
