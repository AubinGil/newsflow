from collections import Counter
from pathlib import Path
from unittest.mock import Mock, patch

import torch
import pytest

from src.serve.app import (
    NewsflowEngine,
    NewsflowJobs,
    RELEVANCE_CEILING,
    RELEVANCE_FLOOR,
    dominant_target,
    relative_relevance,
    safe_static_path,
    standardize,
    strip_duplicate_abstract,
    trigger_airflow_refresh,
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


def test_compare_reports_real_rank_and_category_changes() -> None:
    engine = object.__new__(NewsflowEngine)
    control = [
        {"id": 1, "category": "World"},
        {"id": 2, "category": "Sports"},
        {"id": 3, "category": "World"},
    ]
    variant = [
        {"id": 2, "category": "Sports"},
        {"id": 4, "category": "Culture"},
        {"id": 1, "category": "World"},
    ]

    def fake_feed(_profile_id, limit=13, popularity_weight=0.1, category_cap=4):
        stories = control if popularity_weight == 0.1 and category_cap == 4 else variant
        return {"profile": {}, "stories": stories, "experiment": {}}

    engine.feed = fake_feed
    result = NewsflowEngine.compare(engine, 0, popularity_weight=0.3, category_cap=2)

    assert result["metrics"] == {
        "overlap_at_10": 2,
        "changed_at_10": 1,
        "mean_rank_shift": 1.5,
        "control_categories": 2,
        "variant_categories": 3,
    }


def test_job_runner_rejects_every_command_outside_the_allow_list() -> None:
    jobs = NewsflowJobs(object())

    with pytest.raises(ValueError, match="unknown job"):
        jobs.start("arbitrary_command")


@patch("src.serve.app.subprocess.run")
def test_airflow_bridge_uses_a_fixed_command_without_a_shell(run: Mock) -> None:
    run.return_value = Mock(returncode=0, stdout="[]", stderr="")

    assert trigger_airflow_refresh() == {
        "status": "submitted",
        "dag_id": "newsflow_live_refresh",
    }
    command = run.call_args.args[0]
    assert command == [
        "docker",
        "exec",
        "clinical-fhir-airflow-airflow-api-server-1",
        "airflow",
        "dags",
        "trigger",
        "newsflow_live_refresh",
        "--output",
        "json",
    ]
    assert "shell" not in run.call_args.kwargs
