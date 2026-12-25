"""Check aggregation using synthetic Lean replay records."""

import json

import pytest

from experiments.lean.evaluation import summarize


def write_control_run(root, control="token_masked"):
    root.mkdir()
    task = "T_and_or"
    for seed in summarize.SEEDS:
        for number in ("1", "2"):
            hits = 100 * int(number)
            record = {
                "checkpoint": {"method": "C-HyperNet", "stage": "composition", "held_out": task,
                               "checkpoint_sha256": "test"},
                "suite": {"seed": seed, "suite": number, "bank_identity": f"{seed}-{number}"},
                "control": control, "task": task, "overall_total": 500, "overall_correct": hits,
                "predictions": [
                    {"canonical_global_index": i, "target_event_key": str(i), "task_type": task,
                     "expected_tactic": "a", "predicted_tactic": "a" if i < hits else "b",
                     "correct": i < hits} for i in range(500)
                ],
            }
            (root / f"{seed}_{number}_{task}.json").write_text(json.dumps(record), encoding="utf-8")


def test_single_run_pools_both_suites(tmp_path):
    run = tmp_path / "control"
    write_control_run(run)
    scores = summarize.replay_scores(run, single=True)
    assert scores["T_and_or", "C-HyperNet"] == [30] * 5
    assert list(summarize.summary(scores))[1][-2:] == ["30.000", "0.000000"]


def test_paired_runs_reject_different_questions(tmp_path):
    write_control_run(tmp_path / "mask")
    swap = tmp_path / "swap"
    write_control_run(swap, "within_family_swap")
    path = next(swap.glob("*.json"))
    record = json.loads(path.read_text())
    record["predictions"][0]["target_event_key"] = "different"
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="Questions differ"):
        summarize.replay_scores(tmp_path)


def test_missing_suite_rejected(tmp_path):
    run = tmp_path / "control"
    write_control_run(run)
    next(run.glob("*.json")).unlink()
    with pytest.raises(ValueError, match="distinct evaluation suites"):
        summarize.replay_scores(run, single=True)
