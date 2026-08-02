"""Annotate Newsflow articles with GLiNER and score spans against MIND entities."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_URL = "http://127.0.0.1:8071"
DEFAULT_LABELS = (
    "person", "organization", "location", "geopolitical entity", "event",
    "product", "facility", "work of art", "law", "disease", "technology",
    "sports team",
)


def repo_relative(path: Path) -> str:
    """Render a path relative to the repository root.

    The `runs/*.json` reports are committed, so an absolute path would publish the
    author's home directory. Paths outside the repository are left as they are.
    """
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def normalize_entities(entities: Iterable[dict]) -> list[dict]:
    """Coerce entity records to one shape regardless of backend.

    The HTTP and in-process backends must be byte-comparable for the same
    checkpoint, otherwise a backend change would be indistinguishable from a model
    change in the results table.
    """
    return [
        {
            "start": int(entity["start"]),
            "end": int(entity["end"]),
            "text": entity["text"],
            "label": entity["label"],
            "score": float(entity.get("score", 0.0)),
        }
        for entity in entities
    ]


class GlinerClient:
    """Client for the loopback-only GLiNER service reused by Newsflow."""

    def __init__(self, base_url: str, timeout: float = 120) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()

    def health(self) -> dict:
        response = self.session.get(f"{self.base_url}/health", timeout=5)
        response.raise_for_status()
        return response.json()

    def describe(self) -> dict:
        return {
            "backend": "http",
            "model": self.health().get("model", "unknown"),
            "service_url": self.base_url,
        }

    def extract(self, text: str, labels: Iterable[str], threshold: float) -> list[dict]:
        response = self.session.post(
            f"{self.base_url}/redact",
            json={"text": text, "labels": list(labels), "threshold": threshold},
            timeout=self.timeout,
        )
        response.raise_for_status()
        entities = response.json().get("entities")
        if not isinstance(entities, list):
            raise RuntimeError("GLiNER response does not contain an entity list")
        return normalize_entities(entities)


class LocalGlinerClient:
    """Run a GLiNER checkpoint in-process, with no service to start.

    This is the default path for checkpoint comparisons: it puts GLiNER on the same
    operational footing as the spaCy and gazetteer arms, none of which need a server.
    The HTTP client remains for reproducing the original `nvidia/gliner-PII` row.
    """

    def __init__(self, model_name: str, device: str = "cpu") -> None:
        self.model_name = model_name
        self.device = device
        self._model = None

    def load(self):
        if self._model is None:
            try:
                from gliner import GLiNER
            except ImportError as exc:
                raise RuntimeError(
                    "The gliner package is required for --local-model: pip install gliner"
                ) from exc
            model = GLiNER.from_pretrained(self.model_name)
            self._model = model.to(self.device).eval()
        return self._model

    def health(self) -> dict:
        self.load()
        return {"model": self.model_name}

    def describe(self) -> dict:
        return {"backend": "local", "model": self.model_name, "device": self.device}

    def extract(self, text: str, labels: Iterable[str], threshold: float) -> list[dict]:
        entities = self.load().predict_entities(text, list(labels), threshold=threshold)
        return normalize_entities(entities)


def combined_article_text(title: str, abstract: str) -> tuple[str, int]:
    """Return one inference string and the abstract's starting offset."""
    title, abstract = str(title or ""), str(abstract or "")
    if not title.strip():
        return abstract, 0
    if not abstract.strip():
        return title, len(title)
    return f"{title}\n\n{abstract}", len(title) + 2


def split_article_entities(
    entities: Iterable[dict], title_length: int, abstract_offset: int
) -> tuple[list[dict], list[dict]]:
    """Map combined-text spans back into title and abstract coordinates."""
    title_entities, abstract_entities = [], []
    for raw in entities:
        entity = dict(raw)
        start, end = int(entity["start"]), int(entity["end"])
        if 0 <= start < end <= title_length:
            title_entities.append(entity)
        elif abstract_offset <= start < end:
            entity["start"], entity["end"] = start - abstract_offset, end - abstract_offset
            abstract_entities.append(entity)
    return title_entities, abstract_entities


def reference_spans(value: object) -> set[tuple[int, int]]:
    """Expand MIND SurfaceForms and OccurrenceOffsets into character spans."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return set()
    records = json.loads(value) if isinstance(value, str) else value
    spans = set()
    for record in records or []:
        for surface, start in zip(
            record.get("SurfaceForms") or [], record.get("OccurrenceOffsets") or []
        ):
            start = int(start)
            spans.add((start, start + len(surface)))
    return spans


def predicted_spans(entities: Iterable[dict]) -> set[tuple[int, int]]:
    return {(int(entity["start"]), int(entity["end"])) for entity in entities}


def overlap_matches(
    predicted: set[tuple[int, int]], references: set[tuple[int, int]]
) -> int:
    """Greedily compute one-to-one overlap matches, longest overlap first."""
    candidates = []
    for predicted_span in predicted:
        for reference_span in references:
            left = max(predicted_span[0], reference_span[0])
            right = min(predicted_span[1], reference_span[1])
            if left < right:
                candidates.append((right - left, predicted_span, reference_span))
    used_predictions, used_references = set(), set()
    for _, predicted_span, reference_span in sorted(candidates, reverse=True):
        if predicted_span not in used_predictions and reference_span not in used_references:
            used_predictions.add(predicted_span)
            used_references.add(reference_span)
    return len(used_predictions)


def scores(matches: int, predicted: int, reference: int) -> dict[str, float]:
    precision = matches / predicted if predicted else 0.0
    recall = matches / reference if reference else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def summarize(totals: dict) -> dict:
    return {
        **totals,
        "exact": scores(totals["exact_matches"], totals["predicted"], totals["reference"]),
        "overlap": scores(totals["overlap_matches"], totals["predicted"], totals["reference"]),
    }


def prediction_columns(suffix: str) -> tuple[tuple[str, str], ...]:
    """Every arm writes the same two columns under its own suffix.

    One scorer therefore serves GLiNER, spaCy and the gazetteer, so a difference
    between two arms can never come from a difference in how they were measured.
    """
    return (
        ("title_entities", f"title_entities_{suffix}"),
        ("abstract_entities", f"abstract_entities_{suffix}"),
    )


def blank_totals() -> dict[str, int]:
    return {"predicted": 0, "reference": 0, "exact_matches": 0, "overlap_matches": 0}


def accumulate(articles: pd.DataFrame, suffix: str) -> dict:
    """Total the per-field counts on both denominators."""
    full, restricted = blank_totals(), blank_totals()
    fields = fields_with_references = 0

    for row in articles.itertuples(index=False):
        for source, output in prediction_columns(suffix):
            references = reference_spans(getattr(row, source))
            predictions = predicted_spans(json.loads(getattr(row, output)))
            counts = {
                "predicted": len(predictions),
                "reference": len(references),
                "exact_matches": len(predictions & references),
                "overlap_matches": overlap_matches(predictions, references),
            }
            fields += 1
            for key, value in counts.items():
                full[key] += value
            if references:
                fields_with_references += 1
                for key, value in counts.items():
                    restricted[key] += value

    return {
        "articles": len(articles),
        "fields": fields,
        "fields_with_reference_entities": fields_with_references,
        "full": summarize(full),
        "restricted": summarize(restricted),
    }


def evaluate_annotations(articles: pd.DataFrame, suffix: str = "gliner") -> dict:
    """Score mention detection on two denominators.

    MIND annotates Wikidata-*linked* entities only, so a correctly detected mention
    its linker could not resolve is absent from the reference and scores as a false
    positive. Many fields carry no reference entity at all, yet predictions on them
    still count against precision, where the achievable precision is zero.

    `full` keeps that original denominator for continuity. `restricted` drops fields
    with no reference entity. Recall is identical under both by construction — an
    unreferenced field contributes nothing to either the matches or the reference
    count — so the restriction isolates precision, which is why recall is the
    trustworthy selection signal and precision is only a bounded-above diagnostic.

    When the catalog flag is present, the same scores are also reported split by
    cold-start status. That split exists for the gazetteer arm, but it is computed
    for every arm so the neural arms supply the contrast.
    """
    report = {
        "scope": "mention detection; labels and Wikidata IDs are not evaluated",
        "predictions": suffix,
        "primary_metric": "recall; precision is bounded above by MIND's linker coverage",
        **accumulate(articles, suffix),
    }
    if "in_train_catalog" in articles.columns:
        seen = articles["in_train_catalog"].astype(bool)
        report["by_cold_start"] = {
            "train_catalog": accumulate(articles[seen], suffix),
            "dev_only": accumulate(articles[~seen], suffix),
        }
    return report


def write_rows(rows: list[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(output_path, index=False)


def annotate_articles(
    articles_path: Path,
    output_path: Path,
    client: GlinerClient,
    labels: tuple[str, ...],
    threshold: float,
    limit: int | None = None,
    checkpoint_every: int = 250,
    resume: bool = False,
    report_path: Path | None = None,
) -> dict:
    if not articles_path.is_file():
        raise FileNotFoundError(f"{articles_path} does not exist; run src/data/prepare.py first")
    articles = pd.read_parquet(articles_path).sort_values("item_id")
    required = {
        "item_id", "news_id", "title", "abstract", "title_entities", "abstract_entities"
    }
    missing = required - set(articles.columns)
    if missing:
        raise ValueError(f"articles parquet is missing columns: {sorted(missing)}")
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be positive")
        articles = articles.head(limit)

    rows, completed = [], set()
    if resume and output_path.is_file():
        rows = pd.read_parquet(output_path).to_dict("records")
        completed = {str(row["news_id"]) for row in rows}
    try:
        for row in articles.itertuples(index=False):
            if str(row.news_id) in completed:
                continue
            text, abstract_offset = combined_article_text(row.title, row.abstract)
            entities = client.extract(text, labels, threshold) if text else []
            title_entities, abstract_entities = split_article_entities(
                entities, len(str(row.title or "")), abstract_offset
            )
            record = row._asdict()
            record["title_entities_gliner"] = json.dumps(title_entities, ensure_ascii=False)
            record["abstract_entities_gliner"] = json.dumps(abstract_entities, ensure_ascii=False)
            rows.append(record)
            if checkpoint_every and len(rows) % checkpoint_every == 0:
                write_rows(rows, output_path)
                print(f"annotated {len(rows):,}/{len(articles):,} articles")
    except Exception:
        if rows:
            write_rows(rows, output_path)
        raise

    write_rows(rows, output_path)
    result = pd.DataFrame(rows)
    report = {
        **client.describe(),
        "threshold": threshold,
        "labels": list(labels),
        "output": repo_relative(output_path),
        "evaluation": evaluate_annotations(result),
    }
    report_path = report_path or output_path.with_suffix(".json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def rescore(annotated_path: Path, report_path: Path, suffix: str = "gliner") -> dict:
    """Recompute the report from an existing annotation parquet, with no model call.

    Scoring changes should not require re-running inference; the predictions are
    already on disk. Provenance is carried forward from the previous report so a
    re-scored run still records which checkpoint produced the annotations.
    """
    if not annotated_path.is_file():
        raise FileNotFoundError(f"{annotated_path} does not exist")
    previous = {}
    if report_path.is_file():
        previous = json.loads(report_path.read_text(encoding="utf-8"))
    report = {
        "backend": previous.get("backend", "unknown"),
        "model": previous.get("model", "unknown"),
        "threshold": previous.get("threshold"),
        "labels": previous.get("labels", []),
        "output": repo_relative(annotated_path),
        "rescored_from_annotations": True,
        "evaluation": evaluate_annotations(pd.read_parquet(annotated_path), suffix),
    }
    for key in ("service_url", "device"):
        if key in previous:
            report[key] = previous[key]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--articles", type=Path, default=ROOT / "data/processed/articles.parquet")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/articles_ner.parquet")
    parser.add_argument("--report", type=Path)
    parser.add_argument(
        "--local-model",
        help="run this GLiNER checkpoint in-process (e.g. urchade/gliner_multi-v2.1); "
             "omit to call the HTTP service at --url instead",
    )
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--device", default="cpu", help="torch device for --local-model")
    parser.add_argument(
        "--predictions", default="gliner",
        help="column suffix to score with --rescore (gliner, spacy, gazetteer)",
    )
    parser.add_argument("--labels", nargs="+", default=list(DEFAULT_LABELS))
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--checkpoint-every", type=int, default=250)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--rescore", action="store_true",
        help="recompute the report from an existing --output parquet without calling a model",
    )
    args = parser.parse_args()
    if args.rescore:
        report_path = args.report or args.output.with_suffix(".json")
        print(json.dumps(rescore(args.output, report_path, args.predictions), indent=2))
        return
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    if args.checkpoint_every < 0:
        parser.error("--checkpoint-every cannot be negative")
    if args.local_model:
        client = LocalGlinerClient(args.local_model, args.device)
        try:
            client.health()
        except RuntimeError as exc:
            parser.error(str(exc))
    else:
        client = GlinerClient(args.url, args.timeout)
        try:
            client.health()
        except requests.RequestException as exc:
            parser.error(
                f"GLiNER is unavailable at {args.url}: {exc}. Start the service first, "
                f"or pass --local-model to run a checkpoint in-process."
            )
    report = annotate_articles(
        args.articles, args.output, client, tuple(args.labels), args.threshold,
        args.limit, args.checkpoint_every, args.resume, args.report,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
