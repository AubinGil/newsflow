import unittest

from src.nlp.typed_regex import extract


def types_for(text: str) -> list[tuple[str, str]]:
    return [(span["type"], span["text"]) for span in extract(text)]


class TypedRegexTests(unittest.TestCase):
    def test_money_claims_a_dollar_amount_before_the_ticker_pattern(self):
        self.assertEqual(types_for("It cost $50"), [("money", "$50")])

    def test_ticker_pattern_still_fires_on_symbols(self):
        self.assertIn(("ticker", "$AAPL"), types_for("Shares of $AAPL rose"))

    def test_company_names_carry_their_ticker(self):
        spans = extract("Microsoft announced a deal")
        self.assertEqual(spans[0]["type"], "company_ticker")
        self.assertEqual(spans[0]["ticker"], "MSFT")

    def test_spans_never_overlap(self):
        spans = extract("The 49-27 win on Nov. 5, 2019 was worth $3.6 billion, up 12%")
        for earlier, later in zip(spans, spans[1:]):
            self.assertLessEqual(earlier["end"], later["start"])

    def test_the_types_regex_actually_owns_are_found(self):
        found = types_for(
            "Visit https://example.com at 9:15 p.m. on Nov. 5, 2019: a 49-27 win, up 12%"
        )
        self.assertEqual(
            found,
            [
                ("url", "https://example.com"),
                ("time", "9:15 p.m"),
                ("date", "Nov. 5, 2019"),
                ("score", "49-27"),
                ("percent", "12%"),
            ],
        )

    def test_percent_sign_is_matched_not_only_the_spelled_out_word(self):
        # `%` is not a word character, so a trailing \b would drop every symbol form.
        self.assertEqual(types_for("up 12%"), [("percent", "12%")])
        self.assertEqual(types_for("up 12 percent"), [("percent", "12 percent")])

    def test_empty_text_is_safe(self):
        self.assertEqual(extract(""), [])


if __name__ == "__main__":
    unittest.main()
