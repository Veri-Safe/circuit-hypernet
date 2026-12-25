"""Check the ARC metrics CLI with synthetic data and no model dependencies."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

from experiments.arc_agi_1.verify import verify


ARC = Path(__file__).parent / "arc_agi_1"
PROTOCOL = json.loads((ARC / "parameters.json").read_text(encoding="utf-8"))["evaluation"]
METRIC = PROTOCOL["metric"]


@pytest.fixture
def record():
    scores = {f"task_{i}": 0 for i in range(PROTOCOL["task_count"])}
    scores["task_0"] = 0.5
    mean = 0.5 / len(scores)
    return {
        "primary_metric": METRIC,
        METRIC: mean,
        "selection_view_count": PROTOCOL["test_input_count"] * PROTOCOL["transformed_views_per_input"],
        "score_details": {
            METRIC: {
                "per_task_score": scores,
                "task_count": len(scores),
                "test_case_count": PROTOCOL["test_input_count"],
                "task_score": 0.5,
                "accuracy": mean,
            }
        },
    }


def test_arc_cli_handles_fresh_paths_and_checks_matching_task_ids(tmp_path, record):
    one = tmp_path / "first.json"
    two = tmp_path / "second.json"
    one.write_text(json.dumps(record))
    two.write_text(json.dumps(record))
    command = [sys.executable, str(ARC / "verify.py"), str(one), str(two)]
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, check=True)
    assert result.stdout.count("selected_exact@2 0.125% (400 tasks)") == 2
    scores = record["score_details"][METRIC]["per_task_score"]
    scores["other"] = scores.pop("task_0")
    two.write_text(json.dumps(record))
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode != 0 and "coverage" in result.stderr


@pytest.mark.parametrize("key", ["task_count", "test_case_count", "task_score", "accuracy"])
def test_arc_rejects_inconsistent_totals(record, key):
    record["score_details"][METRIC][key] += 1
    with pytest.raises(ValueError):
        verify(record, PROTOCOL)


def test_arc_rejects_partial_views(record):
    record["selection_view_count"] -= 1
    with pytest.raises(ValueError, match="coverage"):
        verify(record, PROTOCOL)


def test_arc_compact_report_still_checks_input_coverage(record):
    del record["selection_view_count"]
    assert verify(record, PROTOCOL)[0] == record[METRIC]
    record["score_details"][METRIC]["test_case_count"] -= 1
    with pytest.raises(ValueError, match="coverage"):
        verify(record, PROTOCOL)
