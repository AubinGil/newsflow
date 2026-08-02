"""Golden-fixture tests for the MIND preparation step.

The fixture is deliberately small but exercises the cases that silently corrupt
sequence data: a repeated history string, impressions that arrive out of order,
two impressions sharing a timestamp (so the impression id has to break the tie),
dev-only cold-start articles, an empty history, a user with no clicks, a bare
quote character in a headline, and the literal string "NA" as an article field.
"""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from src.data.prepare import prepare

NEWS_TRAIN = [
    ("N101", "sports", "football", 'Team wins the "big one"', "A recap.", "http://x/1", "[]", "[]"),
    ("N102", "news", "world", "Leader visits NA region", "NA", "http://x/2",
     '[{"SurfaceForms": ["NA"], "OccurrenceOffsets": [14]}]', "[]"),
    ("N103", "finance", "markets", "Stocks climb", "Up 2%.", "http://x/3", "[]", "[]"),
    ("N104", "tech", "ai", "Model released", "Details.", "http://x/4", "[]", "[]"),
]
NEWS_DEV = [
    ("N103", "finance", "markets", "Stocks climb", "Up 2%.", "http://x/3", "[]", "[]"),
    ("N201", "sports", "hockey", "Overtime thriller", "Recap.", "http://x/5", "[]", "[]"),
    ("N202", "news", "local", "City council votes", "Result.", "http://x/6", "[]", "[]"),
]
BEHAVIORS_TRAIN = [
    ("2", "U1", "11/11/2019 10:00:00 AM", "N101 N102", "N103-1 N104-0"),
    ("1", "U1", "11/11/2019 9:00:00 AM", "N101 N102", "N104-1"),
    ("4", "U2", "11/11/2019 8:00:00 AM", "", "N101-1 N102-0"),
    ("3", "U2", "11/11/2019 8:00:00 AM", "", "N102-1"),
    ("5", "U3", "11/12/2019 1:00:00 PM", "N104", "N101-0 N103-0"),
]
BEHAVIORS_DEV = [
    ("6", "U1", "11/14/2019 10:00:00 AM", "N101", "N201-1 N103-0"),
    ("7", "U4", "11/14/2019 11:00:00 AM", "N103", "N202-1 N201-1"),
]


def write_fixture(root: Path) -> Path:
    for split_dir, news, behaviors in (
        ("MINDsmall_train", NEWS_TRAIN, BEHAVIORS_TRAIN),
        ("MINDsmall_dev", NEWS_DEV, BEHAVIORS_DEV),
    ):
        target = root / split_dir
        target.mkdir(parents=True, exist_ok=True)
        (target / "news.tsv").write_text(
            "".join("\t".join(row) + "\n" for row in news), encoding="utf-8"
        )
        (target / "behaviors.tsv").write_text(
            "".join("\t".join(row) + "\n" for row in behaviors), encoding="utf-8"
        )
    return root


class PrepareTests(unittest.TestCase):
    def setUp(self):
        self._temp = TemporaryDirectory()
        root = Path(self._temp.name)
        self.output_dir = root / "processed"
        self.stats = prepare(write_fixture(root / "mind"), self.output_dir)
        self.addCleanup(self._temp.cleanup)

    def frame(self, name):
        return pd.read_parquet(self.output_dir / name)

    def test_catalog_unions_both_splits_and_deduplicates(self):
        self.assertEqual(self.stats["articles"], {
            "total_union": 6, "train_catalog": 4, "dev_catalog": 3, "dev_only": 2,
        })
        articles = self.frame("articles.parquet")
        self.assertEqual(len(articles), 6)
        self.assertEqual(articles.news_id.tolist(),
                         ["N101", "N102", "N103", "N104", "N201", "N202"])

    def test_item_ids_are_one_based_so_zero_stays_free_for_padding(self):
        vocab = json.loads((self.output_dir / "item_vocab.json").read_text(encoding="utf-8"))
        self.assertEqual(min(vocab.values()), 1)
        self.assertEqual(self.stats["padding_item_id"], 0)
        self.assertNotIn(0, vocab.values())

    def test_shared_article_is_flagged_in_both_catalogs(self):
        articles = self.frame("articles.parquet").set_index("news_id")
        self.assertTrue(articles.loc["N103", "in_train_catalog"])
        self.assertTrue(articles.loc["N103", "in_dev_catalog"])
        self.assertFalse(articles.loc["N201", "in_train_catalog"])

    def test_history_is_taken_once_and_clicks_append_in_time_order(self):
        sequence = self.frame("train_sequences.parquet").set_index("user_id").loc["U1"]
        # History appears on both of U1's rows but must be counted once, and the
        # 9am click must precede the 10am one despite the file listing 10am first.
        self.assertEqual(list(sequence.article_ids), ["N101", "N102", "N104", "N103"])
        self.assertEqual(sequence.history_length, 2)
        self.assertEqual(sequence.impression_clicks, 2)
        self.assertEqual(sequence.sequence_length, 4)

    def test_impression_id_breaks_timestamp_ties(self):
        sequence = self.frame("train_sequences.parquet").set_index("user_id").loc["U2"]
        # Both impressions are 8:00:00 AM; impression 3 must sort before 4.
        self.assertEqual(list(sequence.article_ids), ["N102", "N101"])
        self.assertEqual(sequence.history_length, 0)

    def test_user_with_no_clicks_keeps_history_only(self):
        sequence = self.frame("train_sequences.parquet").set_index("user_id").loc["U3"]
        self.assertEqual(list(sequence.article_ids), ["N104"])
        self.assertEqual(sequence.impression_clicks, 0)

    def test_training_samples_start_at_position_one(self):
        samples = self.frame("train_samples.parquet")
        self.assertEqual(self.stats["train_samples"], 4)
        self.assertEqual(len(samples), 4)
        self.assertEqual(samples.position.min(), 1)
        # U1 contributes 3 targets, U2 one, U3 none (a length-1 sequence has no target).
        self.assertEqual(samples.user_id.value_counts().to_dict(), {"U1": 3, "U2": 1})

    def test_cold_start_counts_unique_articles_and_events_separately(self):
        cold = self.stats["cold_start"]
        self.assertEqual(cold["unique_dev_clicked_articles_absent_from_train"], 2)
        self.assertEqual(cold["dev_click_events_absent_from_train"], 3)

    def test_literal_na_and_quotes_survive_parsing(self):
        articles = self.frame("articles.parquet").set_index("news_id")
        self.assertEqual(articles.loc["N102", "abstract"], "NA")
        self.assertEqual(articles.loc["N101", "title"], 'Team wins the "big one"')

    def test_missing_input_names_the_download_step(self):
        with TemporaryDirectory() as empty:
            with self.assertRaises(FileNotFoundError) as caught:
                prepare(Path(empty), Path(empty) / "out")
        self.assertIn("download_mind.py", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
