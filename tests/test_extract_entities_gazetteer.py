import json
import unittest

import pandas as pd

from src.nlp.extract_entities_gazetteer import (
    build_gazetteer,
    match_spans,
    surface_forms,
)


def article(news_id: str, in_train: bool, forms: list[str]) -> dict:
    entities = json.dumps([{"SurfaceForms": forms, "OccurrenceOffsets": [0] * len(forms)}])
    return {
        "news_id": news_id,
        "in_train_catalog": in_train,
        "title_entities": entities,
        "abstract_entities": "[]",
    }


class GazetteerConstructionTests(unittest.TestCase):
    """The train flag is the leakage boundary for this arm."""

    def setUp(self):
        self.frame = pd.DataFrame([
            article("N1", True, ["Toronto", "Ada Lovelace"]),
            article("N2", True, ["Toronto"]),
            article("N3", False, ["Reykjavik"]),
        ])

    def test_dev_only_articles_never_enter_the_gazetteer(self):
        # Building from the union catalog would hand the arm its own answers.
        self.assertNotIn("Reykjavik", build_gazetteer(self.frame))

    def test_contributors_are_tracked_so_self_supplied_forms_can_be_withheld(self):
        gazetteer = build_gazetteer(self.frame)
        self.assertEqual(gazetteer["Toronto"], {"N1", "N2"})
        self.assertEqual(gazetteer["Ada Lovelace"], {"N1"})

    def test_surface_forms_tolerate_missing_annotations(self):
        self.assertEqual(surface_forms(None), [])
        self.assertEqual(surface_forms("[]"), [])


class MatchingTests(unittest.TestCase):
    def lookup(self, *forms: str) -> dict[str, str]:
        return {form: form for form in forms}

    def test_longest_match_wins_and_consumes_the_span(self):
        spans = match_spans(
            "Ada Lovelace spoke", self.lookup("Ada", "Ada Lovelace"), 12, False
        )
        self.assertEqual([(s["start"], s["end"]) for s in spans], [(0, 12)])

    def test_matching_is_token_aligned_not_substring(self):
        # "Ada" must not fire inside "Adamant".
        self.assertEqual(match_spans("Adamant plans", self.lookup("Ada"), 12, False), [])

    def test_matches_do_not_overlap(self):
        spans = match_spans("Ada Lovelace", self.lookup("Ada Lovelace", "Lovelace"), 12, False)
        self.assertEqual(len(spans), 1)

    def test_a_withheld_form_falls_through_to_a_shorter_candidate(self):
        # Leave-one-out must not block the position outright, or withholding a long
        # form would silently suppress a legitimate shorter match inside it.
        spans = match_spans(
            "Ada Lovelace spoke",
            self.lookup("Ada", "Ada Lovelace"),
            12,
            False,
            allowed=lambda form: form != "Ada Lovelace",
        )
        self.assertEqual([s["text"] for s in spans], ["Ada"])

    def test_case_sensitivity_is_the_variant_under_test(self):
        self.assertEqual(match_spans("ada spoke", self.lookup("Ada"), 12, False), [])
        self.assertEqual(
            len(match_spans("ada spoke", {"ada": "Ada"}, 12, True)), 1
        )


if __name__ == "__main__":
    unittest.main()
