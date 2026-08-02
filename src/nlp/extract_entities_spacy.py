"""Annotate Newsflow articles with spaCy's supervised NER, as a baseline arm.

No label mapping is applied. The scorer measures mention detection only — labels and
Wikidata IDs are explicitly out of scope — so spaCy's OntoNotes inventory is consumed
as-is by taking every span it emits. A hand-built type mapping would itself need
defending and could only move the result.

The article text is assembled by the same `combined_article_text` used for GLiNER, so
both arms read identical input and the comparison isolates the model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.nlp.extract_entities import (
    combined_article_text,
    evaluate_annotations,
    normalize_entities,
    repo_relative,
    split_article_entities,
    write_rows,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = "en_core_web_trf"
# NER needs the transformer only; the rest of the pipeline is cost without effect here.
EXCLUDED = ["parser", "lemmatizer", "tagger", "attribute_ruler"]


def load_pipeline(model_name: str):
    try:
        import spacy
    except ImportError as exc:
        raise RuntimeError(
            "spaCy is required: pip install spacy spacy-curated-transformers && "
            "python -m spacy download en_core_web_trf"
        ) from exc
    try:
        return spacy.load(model_name, exclude=EXCLUDED)
    except OSError as exc:
        raise RuntimeError(
            f"spaCy model {model_name} is not installed: python -m spacy download {model_name}"
        ) from exc


def document_entities(doc) -> list[dict]:
    """Every span spaCy emits, with no type filtering.

    spaCy exposes no per-entity confidence in this pipeline, so the score field is
    left at its default rather than being invented.
    """
    return normalize_entities(
        {"start": ent.start_char, "end": ent.end_char, "text": ent.text, "label": ent.label_}
        for ent in doc.ents
    )


def annotate(
    articles_path: Path,
    output_path: Path,
    report_path: Path,
    model_name: str,
    limit: int | None,
    batch_size: int,
) -> dict:
    if not articles_path.is_file():
        raise FileNotFoundError(f"{articles_path} does not exist; run src/data/prepare.py first")
    articles = pd.read_parquet(articles_path).sort_values("item_id")
    if limit:
        articles = articles.head(limit)

    nlp = load_pipeline(model_name)
    records = list(articles.itertuples(index=False))
    texts = [combined_article_text(row.title, row.abstract) for row in records]

    rows = []
    for row, (text, abstract_offset), doc in zip(
        records, texts, nlp.pipe((text for text, _ in texts), batch_size=batch_size)
    ):
        title_entities, abstract_entities = split_article_entities(
            document_entities(doc), len(str(row.title or "")), abstract_offset
        )
        record = row._asdict()
        record["title_entities_spacy"] = json.dumps(title_entities, ensure_ascii=False)
        record["abstract_entities_spacy"] = json.dumps(abstract_entities, ensure_ascii=False)
        rows.append(record)

    write_rows(rows, output_path)
    report = {
        "backend": "spacy",
        "model": model_name,
        "pipeline_excluded": EXCLUDED,
        "label_mapping": "none; every emitted span is scored",
        "output": repo_relative(output_path),
        "evaluation": evaluate_annotations(pd.DataFrame(rows), "spacy"),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--articles", type=Path, default=ROOT / "data/processed/articles.parquet")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "data/processed/articles_ner_spacy_1000.parquet"
    )
    parser.add_argument("--report", type=Path, default=ROOT / "runs/spacy-ner-1000.json")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    report = annotate(
        args.articles, args.output, args.report, args.model, args.limit, args.batch_size
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
