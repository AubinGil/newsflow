from datetime import datetime, timedelta, timezone
from unittest.mock import Mock, patch
from src.ingest.rss import assign_item_ids, canonical_url, live_news_id, retain_recent

def test_live_identity_is_canonical_and_stable():
    assert canonical_url("HTTPS://Example.com/story/#x") == "https://example.com/story"
    assert live_news_id("HTTPS://Example.com/story/#x") == live_news_id("https://example.com/story")

def test_live_ids_are_above_frozen_vocab_and_stable():
    old = {"old": {"news_id": "old", "item_id": 101}}
    rows = assign_item_ids([{"news_id": "old"}, {"news_id": "new"}], 100, old)
    assert [r["item_id"] for r in rows] == [101, 102]

def test_retention_uses_durable_first_seen_time():
    now = datetime(2026, 8, 3, tzinfo=timezone.utc)
    rows = [{"news_id": "fresh", "first_seen": (now-timedelta(hours=47)).isoformat()},
            {"news_id": "stale", "first_seen": (now-timedelta(hours=49)).isoformat()}]
    kept, pruned = retain_recent(rows, now, 48)
    assert [row["news_id"] for row in kept] == ["fresh"]
    assert pruned == 1

def test_one_broken_feed_does_not_abort_the_others():
    good = Mock(content=b"<rss><channel><title>Good</title><item><title>T</title>"
                        b"<link>https://example.com/t</link></item></channel></rss>")
    good.raise_for_status.return_value = None
    with patch("src.ingest.rss.requests.get", side_effect=[__import__("requests").ConnectionError(), good]):
        from src.ingest.rss import fetch_entries
        rows = fetch_entries(["https://broken.test/rss", "https://good.test/rss"])
    assert [row["title"] for row in rows] == ["T"]
