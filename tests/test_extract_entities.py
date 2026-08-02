import json
import unittest

import pandas as pd

from src.nlp.extract_entities import (
    combined_article_text,
    evaluate_annotations,
    overlap_matches,
    reference_spans,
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
        report = evaluate_annotations(frame)
        self.assertEqual(report["exact_matches"], 0)
        self.assertEqual(report["overlap_matches"], 1)
        self.assertEqual(report["overlap"]["f1"], 1.0)


if __name__ == "__main__":
    unittest.main()
