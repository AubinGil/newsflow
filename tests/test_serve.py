from collections import Counter
from pathlib import Path

import torch

from src.serve.app import (
    RELEVANCE_CEILING,
    RELEVANCE_FLOOR,
    dominant_target,
    relative_relevance,
    safe_static_path,
    standardize,
    strip_duplicate_abstract,
)


def test_safe_static_path_serves_files_inside_web_root(tmp_path: Path) -> None:
    index = tmp_path / "index.html"
    index.write_text("ok", encoding="utf-8")

    assert safe_static_path(tmp_path, "/") == index
    assert safe_static_path(tmp_path, "/index.html") == index


def test_safe_static_path_rejects_traversal(tmp_path: Path) -> None:
    outside = tmp_path.parent / "outside.txt"
    outside.write_text("private", encoding="utf-8")

    assert safe_static_path(tmp_path, "/../outside.txt") is None
    assert safe_static_path(tmp_path, "/%2e%2e/outside.txt") is None


def test_broad_reader_claims_no_profile_slot() -> None:
    # Equal news and tv interest previously filled both World watcher and Culture mix,
    # so the demo offered one dev user twice under two names.
    assert dominant_target(Counter({"news": 5, "tv": 5})) is None
    assert dominant_target(Counter({"news": 6, "tv": 5})) == "World watcher"
    assert dominant_target(Counter({"tv": 5, "news": 4})) == "Culture mix"


def test_thin_history_claims_no_profile_slot() -> None:
    assert dominant_target(Counter({"sports": 2})) is None
    assert dominant_target(Counter({"sports": 3})) == "Sports desk"


def test_relevance_spreads_across_the_shown_set() -> None:
    # The blended scores of a real feed sit within a hair of each other far out in the
    # catalog tail; an absolute mapping pinned all of them to the ceiling.
    grades = relative_relevance([8.41, 8.39, 8.38, 8.02])

    assert grades[0] == RELEVANCE_CEILING
    assert grades[-1] == RELEVANCE_FLOOR
    assert grades == sorted(grades, reverse=True)
    assert len(set(grades)) > 1


def test_relevance_handles_degenerate_inputs() -> None:
    assert relative_relevance([]) == []
    assert relative_relevance([3.0]) == [RELEVANCE_CEILING]
    assert relative_relevance([2.5, 2.5]) == [RELEVANCE_CEILING, RELEVANCE_CEILING]


def test_abstract_restating_the_headline_is_dropped() -> None:
    title = "The Day in Sports: Wednesday, October 30, 2019"

    assert strip_duplicate_abstract(title, "The Day in Sports: Wednesday, October 30, 2019") == ""
    assert strip_duplicate_abstract(title, "  the day in sports wednesday october 30 2019 ") == ""
    assert strip_duplicate_abstract(title, "") == ""
    assert strip_duplicate_abstract(title, "Scores and standings from Wednesday.") == "Scores and standings from Wednesday."


def test_standardize_preserves_masked_values() -> None:
    values = torch.tensor([1.0, 2.0, 3.0, -torch.inf])

    result = standardize(values)

    assert torch.isneginf(result[-1])
    assert torch.isclose(result[:3].mean(), torch.tensor(0.0), atol=1e-6)
    assert torch.isclose(result[:3].std(), torch.tensor(1.0), atol=1e-6)
