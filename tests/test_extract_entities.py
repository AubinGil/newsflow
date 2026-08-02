import json
import unittest

import pandas as pd

from src.nlp.extract_entities import (
    ROOT,
    LocalGlinerClient,
    combined_article_text,
    evaluate_annotations,
    normalize_entities,
    overlap_matches,
    reference_spans,
    repo_relative,
    split_article_entities,
)


class ExtractEntitiesTests(unittest.TestCase):
    def test_combined_offsets_split_back_into_source_fields(self):
        text, abstract_offset = combined_article_text("Ada joins Acme", "Based in Toronto")
        self.assertEqual(text, "Ada joins Acme\n\nBased in Toronto")
        entities = [
            {"start": 0, "end": 3, "text": "Ada", "label": "person", "score": 0.9},
            {
                "start": abstract_offset + 9,
                "end": abstract_offset + 16,
                "text": "Toronto",
                "label": "location",
                "score": 0.8,
            },
        ]
        title, abstract = split_article_entities(entities, len("Ada joins Acme"), abstract_offset)
        self.assertEqual((title[0]["start"], title[0]["end"]), (0, 3))
        self.assertEqual((abstract[0]["start"], abstract[0]["end"]), (9, 16))

    def test_reference_spans_expand_mind_annotations(self):
        value = json.dumps([
            {"SurfaceForms": ["Queen Elizabeth"], "OccurrenceOffsets": [11]}
        ])
        self.assertEqual(reference_spans(value), {(11, 26)})

    def test_combined_text_preserves_source_offsets(self):
        text, abstract_offset = combined_article_text("  Ada", "Toronto ")
        self.assertEqual(text, "  Ada\n\nToronto ")
        self.assertEqual(abstract_offset, 7)

    def test_overlap_matching_is_one_to_one(self):
        predicted = {(0, 5), (2, 6)}
        references = {(1, 4)}
        self.assertEqual(overlap_matches(predicted, references), 1)

    def test_evaluation_reports_exact_and_boundary_tolerant_scores(self):
        frame = pd.DataFrame([{
            "title_entities": json.dumps([
                {"SurfaceForms": ["Toronto"], "OccurrenceOffsets": [9]}
            ]),
            "abstract_entities": "[]",
            "title_entities_gliner": json.dumps([
                {"start": 8, "end": 16, "text": " Toronto", "label": "location"}
            ]),
            "abstract_entities_gliner": "[]",
        }])
        report = evaluate_annotations(frame)["full"]
        self.assertEqual(report["exact_matches"], 0)
        self.assertEqual(report["overlap_matches"], 1)
        self.assertEqual(report["overlap"]["f1"], 1.0)


class DenominatorTests(unittest.TestCase):
    """MIND annotates linked entities only, so the precision denominator is contested.

    One field carries a reference and is matched exactly; the second carries no
    reference at all but still receives two predictions. Those two predictions are
    unavoidable false positives under the full denominator.
    """

    def setUp(self):
        self.report = evaluate_annotations(pd.DataFrame([{
            "title_entities": json.dumps([
                {"SurfaceForms": ["Toronto"], "OccurrenceOffsets": [0]}
            ]),
            "abstract_entities": "[]",
            "title_entities_gliner": json.dumps([
                {"start": 0, "end": 7, "text": "Toronto", "label": "location"}
            ]),
            "abstract_entities_gliner": json.dumps([
                {"start": 0, "end": 3, "text": "Ada", "label": "person"},
                {"start": 8, "end": 12, "text": "Acme", "label": "organization"},
            ]),
        }]))

    def test_recall_is_invariant_to_the_restriction(self):
        # Unreferenced fields add nothing to matches or to the reference count, so
        # restricting the denominator cannot move recall. This is why recall is the
        # selection signal and precision is only a diagnostic.
        self.assertEqual(
            self.report["full"]["exact"]["recall"],
            self.report["restricted"]["exact"]["recall"],
        )

    def test_restriction_only_removes_unanswerable_false_positives(self):
        self.assertEqual(self.report["full"]["predicted"], 3)
        self.assertEqual(self.report["restricted"]["predicted"], 1)
        self.assertEqual(self.report["full"]["exact"]["precision"], 1 / 3)
        self.assertEqual(self.report["restricted"]["exact"]["precision"], 1.0)

    def test_field_counts_expose_how_much_of_the_reference_is_missing(self):
        self.assertEqual(self.report["fields"], 2)
        self.assertEqual(self.report["fields_with_reference_entities"], 1)

    def test_both_denominators_are_always_reported_together(self):
        self.assertIn("full", self.report)
        self.assertIn("restricted", self.report)
        self.assertIn("recall", self.report["primary_metric"])


class BackendTests(unittest.TestCase):
    """The HTTP and in-process backends must be interchangeable for a fixed checkpoint."""

    def test_normalization_makes_backends_byte_comparable(self):
        # numpy-ish scalars from the in-process model vs JSON numbers from the service
        from_service = [{"start": 0, "end": 3, "text": "Ada", "label": "person", "score": 0.9}]
        from_local = [{"start": 0.0, "end": 3.0, "text": "Ada", "label": "person", "score": 0.9}]
        self.assertEqual(normalize_entities(from_service), normalize_entities(from_local))

    def test_normalization_defaults_a_missing_score(self):
        normalized = normalize_entities([{"start": 1, "end": 2, "text": "x", "label": "y"}])
        self.assertEqual(normalized[0]["score"], 0.0)

    def test_local_client_records_its_checkpoint_without_loading_it(self):
        client = LocalGlinerClient("urchade/gliner_multi-v2.1")
        self.assertEqual(
            client.describe(),
            {"backend": "local", "model": "urchade/gliner_multi-v2.1", "device": "cpu"},
        )

    def test_report_provenance_distinguishes_the_two_backends(self):
        local = LocalGlinerClient("some/checkpoint").describe()
        self.assertEqual(local["backend"], "local")
        self.assertNotIn("service_url", local)


class ReportPathTests(unittest.TestCase):
    """The runs/*.json reports are committed, so they must not carry local paths."""

    def test_paths_inside_the_repository_are_recorded_relative(self):
        self.assertEqual(
            repo_relative(ROOT / "runs" / "example.json"), "runs/example.json"
        )

    def test_paths_outside_the_repository_are_left_alone(self):
        outside = ROOT.parent / "elsewhere.json"
        self.assertEqual(repo_relative(outside), str(outside))


class MultiArmScoringTests(unittest.TestCase):
    """One scorer serves every arm, so arms cannot differ by how they were measured."""

    def frame(self, suffix: str, in_train: bool = True) -> pd.DataFrame:
        return pd.DataFrame([{
            "title_entities": json.dumps([
                {"SurfaceForms": ["Toronto"], "OccurrenceOffsets": [0]}
            ]),
            "abstract_entities": "[]",
            f"title_entities_{suffix}": json.dumps([
                {"start": 0, "end": 7, "text": "Toronto", "label": "GPE"}
            ]),
            f"abstract_entities_{suffix}": "[]",
            "in_train_catalog": in_train,
        }])

    def test_a_different_arm_is_scored_by_naming_its_columns(self):
        report = evaluate_annotations(self.frame("spacy"), "spacy")
        self.assertEqual(report["predictions"], "spacy")
        self.assertEqual(report["full"]["exact"]["recall"], 1.0)

    def test_missing_columns_for_an_arm_fail_loudly(self):
        with self.assertRaises(AttributeError):
            evaluate_annotations(self.frame("spacy"), "gazetteer")

    def test_cold_start_split_partitions_the_articles(self):
        frame = pd.concat([self.frame("gliner", True), self.frame("gliner", False)])
        report = evaluate_annotations(frame)
        self.assertEqual(report["articles"], 2)
        self.assertEqual(report["by_cold_start"]["train_catalog"]["articles"], 1)
        self.assertEqual(report["by_cold_start"]["dev_only"]["articles"], 1)

    def test_split_is_omitted_when_the_catalog_flag_is_absent(self):
        frame = self.frame("gliner").drop(columns=["in_train_catalog"])
        self.assertNotIn("by_cold_start", evaluate_annotations(frame))


if __name__ == "__main__":
    unittest.main()
