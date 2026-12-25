"""Recompute ARC-AGI-1 exact@2 from local evaluator outputs."""

import argparse
import json
from math import fsum, isclose
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def verify(record, protocol, task_ids=None):
    """Check one full run, using the same task IDs across all supplied runs."""
    metric = protocol["metric"]
    if record["primary_metric"] != metric:
        raise ValueError(f"Expected the primary metric {metric}")
    detail = record["score_details"][metric]
    scores = detail["per_task_score"]
    expected_views = protocol["test_input_count"] * protocol["transformed_views_per_input"]
    if not (
        isinstance(scores, dict)
        and len(scores) == detail["task_count"] == protocol["task_count"]
        and detail["test_case_count"] == protocol["test_input_count"]
        and ("selection_view_count" not in record or record["selection_view_count"] == expected_views)
        and (task_ids is None or scores.keys() == task_ids)
    ):
        raise ValueError("Inconsistent task, input or view coverage")
    if not all(type(score) in (int, float) and 0 <= score <= 1 for score in scores.values()):
        raise ValueError("Expected a score between zero and one for each task")
    total = fsum(scores.values())
    mean = total / len(scores)
    if not (
        isclose(total, detail["task_score"])
        and isclose(mean, record[metric])
        and isclose(mean, detail["accuracy"])
    ):
        raise ValueError("Reported score differs from the mean over tasks")
    return mean, set(scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", nargs="+", type=Path, help="metrics.json from a complete evaluation")
    args = parser.parse_args()
    protocol = json.loads((ROOT / "parameters.json").read_text(encoding="utf-8"))["evaluation"]
    task_ids = None
    for path in args.metrics:
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            mean, task_ids = verify(record, protocol, task_ids)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            parser.error(f"{path}: {exc}")
        note = "" if "selection_view_count" in record else " (view count unavailable)"
        print(f"{path}  {protocol['metric']} {100 * mean:.3f}% ({len(task_ids)} tasks){note}")


if __name__ == "__main__":
    main()
