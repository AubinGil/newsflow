import sys
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "eval"))

from evaluate_blend import freshness_scores  # noqa: E402


class FreshnessPriorTests(unittest.TestCase):
    """The recency prior must mirror the popularity prior's shape exactly.

    If the two priors were normalized or floored differently, a blend comparison
    between them would measure the shaping rather than the signal.
    """

    def setUp(self):
        self.latest = datetime(2019, 11, 15, 12, 0, 0)
        self.window = 24.0

    def scores(self, ages_in_hours: dict[int, float]) -> np.ndarray:
        earliest = {
            item: self.latest - timedelta(hours=age) for item, age in ages_in_hours.items()
        }
        return freshness_scores(earliest, self.latest, 5, self.window)

    def test_fresher_articles_score_higher(self):
        scores = self.scores({1: 0.0, 2: 6.0, 3: 20.0})
        self.assertGreater(scores[1], scores[2])
        self.assertGreater(scores[2], scores[3])

    def test_articles_older_than_the_window_fall_to_the_floor(self):
        # Anything outside the window must be indistinguishable from an article never
        # seen at all, exactly as zero clicks in the window is for popularity.
        scores = self.scores({1: 0.0, 2: 24.0, 3: 100.0})
        self.assertEqual(scores[2], scores[3])
        self.assertEqual(scores[2], scores[4])

    def test_the_prior_is_standardized(self):
        scores = self.scores({1: 0.0, 2: 6.0, 3: 20.0})
        self.assertAlmostEqual(float(scores.mean()), 0.0, places=5)
        self.assertAlmostEqual(float(scores.std()), 1.0, places=4)

    def test_an_empty_signal_does_not_divide_by_zero(self):
        scores = freshness_scores({}, self.latest, 5, self.window)
        self.assertTrue(np.all(scores == 0))

    def test_padding_row_is_included_so_item_ids_stay_aligned(self):
        # Item IDs are 1-based; index 0 is the padding row and must exist.
        self.assertEqual(len(self.scores({1: 0.0})), 5)


if __name__ == "__main__":
    unittest.main()
