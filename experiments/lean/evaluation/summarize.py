"""Summarize Lean replay outputs or externally supplied counts as CSV."""

import argparse
import csv
import json
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import mean, stdev
import sys


SEEDS = ("42", "193", "21", "83", "29")
ATOMIC = ("S_and", "S_or_l", "S_or_r", "S_id")
COMPOSITIONS = ("T_and_or", "T_or_and", "T_and_or_and", "T_nested_and", "T_nested_or")
METHODS = ("Query-only", "Raw-weight", "Hidden", "C-HyperNet")
CONTROLS = ("batch_shuffle", "within_family_swap", "token_masked")


def records(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def csv_counts(counts_path, paired_path):
    counts = {}
    for row in records(counts_path):
        key = tuple(row[k] for k in ("metric", "method", "seed", "suite", "held_out", "task"))
        correct = int(row["correct"])
        if key in counts or int(row["total"]) != 500 or not 0 <= correct <= 500:
            raise ValueError(f"Invalid family counts for {key}")
        counts[key] = correct

    controls = {}
    for row in records(paired_path):
        control, seed, suite, fold = key = tuple(
            row[k] for k in ("control", "seed", "suite", "held_out")
        )
        both, lost, gained, neither, changed = (
            int(row[k]) for k in ("both_correct", "matched_only", "control_only",
                                  "neither_correct", "changed_tactics")
        )
        matched = counts["held_out", "C-HyperNet", seed, suite, fold, fold]
        if (key in controls or min(both, lost, gained, neither) < 0
                or both + lost + gained + neither != 500 or both + lost != matched
                or not lost + gained <= changed <= 500):
            raise ValueError(f"Invalid paired counts for {key}")
        controls[key] = both + gained

    return counts, controls


def replay_scores(root, single=False):
    """Validate exact matches and pair the same questions across replay runs."""
    banks, questions, checkpoints = {}, {}, {}
    runs = defaultdict(dict)
    for path in sorted(root.rglob("[0-9]*_*_*.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        model, suite = result["checkpoint"], result["suite"]
        method, stage, fold = (model[k] for k in ("method", "stage", "held_out"))
        seed, number = suite["seed"], suite["suite"]
        task, control = result["task"], result["control"]
        if seed not in SEEDS or number not in ("1", "2") or path.name != f"{seed}_{number}_{task}.json":
            raise ValueError(f"Invalid suite or file name in {path}")
        if banks.setdefault((seed, number), suite["bank_identity"]) != suite["bank_identity"]:
            raise ValueError(f"Conflicting bank identities in {path}")
        checkpoint = model["checkpoint_sha256"]
        if checkpoints.setdefault((method, stage, fold), checkpoint) != checkpoint:
            raise ValueError(f"Conflicting checkpoint identities in {path}")

        predictions = result["predictions"]
        targets = {}
        correct = 0
        for row in predictions:
            hit = row["predicted_tactic"] == row["expected_tactic"]
            if row["task_type"] != task or row["correct"] != hit:
                raise ValueError(f"Prediction metadata differs in {path}")
            targets[row["canonical_global_index"]] = (row["target_event_key"], row["expected_tactic"])
            correct += hit
        if (len(targets) != 500 or len(predictions) != 500 or result["overall_total"] != 500
                or correct != result["overall_correct"]):
            raise ValueError(f"Incomplete or inconsistent predictions in {path}")
        if questions.setdefault((seed, number, task), targets) != targets:
            raise ValueError(f"Questions differ across runs in {path}")

        run = runs[method, stage, fold, control]
        if (seed, number, task) in run:
            raise ValueError(f"Duplicate replay in {path}")
        run[seed, number, task] = correct

    if len(set(banks.values())) != len(SEEDS) * 2:
        raise ValueError("Expected ten distinct evaluation suites")
    if single and len(runs) != 1:
        raise ValueError("Supply exactly one evaluation run with --single")
    counts, controls = {}, {}
    for (method, stage, fold, control), run in runs.items():
        if control != "matched":
            expected_stage = "batch_shuffle" if control == "batch_shuffle" else "composition"
            if (control not in CONTROLS or method != "C-HyperNet" or stage != expected_stage
                    or fold not in COMPOSITIONS):
                raise ValueError(f"Invalid control {method}, {stage}, {fold}, {control}")
            tasks = (fold,)
        elif stage in ("atomic", "zero_shot") and not fold and method in ("Base", *METHODS):
            tasks = ATOMIC if stage == "atomic" else COMPOSITIONS
        elif stage == "composition" and fold in COMPOSITIONS and method in ("Direct SFT", *METHODS):
            tasks = ATOMIC + COMPOSITIONS
        else:
            raise ValueError(f"Invalid checkpoint {method}, {stage}, {fold}")
        if set(run) != {(seed, number, task) for seed, number in banks for task in tasks}:
            raise ValueError(f"Unexpected or missing task for {method}, {stage}, {fold}, {control}")
        if single:
            return {
                (task, method): [
                    Decimal(100 * (run[seed, "1", task] + run[seed, "2", task])) / 1000
                    for seed in SEEDS
                ] for task in tasks
            }
        for (seed, number, task), correct in run.items():
            if control != "matched":
                controls[control, seed, number, fold] = correct
            else:
                metric = stage
                if stage == "composition":
                    metric = "atomic_after" if task in ATOMIC else "held_out" if task == fold else "seen"
                counts[metric, method, seed, number, fold, task] = correct
    return collect_scores(counts, controls)


def collect_scores(counts, controls):
    # The equal family sizes make pooling equivalent to averaging family
    # accuracies within each suite, then averaging the two suite scores.
    scores = defaultdict(list)
    for seed in SEEDS:
        for metric in ("atomic", "zero_shot", "held_out", "seen", "atomic_after"):
            initial = metric in ("atomic", "zero_shot")
            families = ATOMIC if metric in ("atomic", "atomic_after") else COMPOSITIONS
            for method in (("Base" if initial else "Direct SFT"), *METHODS):
                cells = [
                    counts.pop((metric, method, seed, suite, fold, task))
                    for suite in ("1", "2")
                    for fold in (("",) if initial else COMPOSITIONS)
                    for task in families
                    if (fold == task) == (metric == "held_out")
                ]
                score = Decimal(100 * sum(cells)) / (500 * len(cells))
                scores[metric, method].append(score)
                if metric == "atomic_after":
                    before = "Base" if method == "Direct SFT" else method
                    scores["atomic_change_pp", method].append(score - scores["atomic", before][-1])

        for control in CONTROLS:
            total = sum(controls.pop((control, seed, suite, fold))
                        for suite in ("1", "2") for fold in COMPOSITIONS)
            score = Decimal(100 * total) / 5000
            scores[control, "C-HyperNet"].append(score)
            scores[control + "_change_pp", "C-HyperNet"].append(
                score - scores["held_out", "C-HyperNet"][-1]
            )

    if counts or controls:
        raise ValueError("Unrecognized family or control records")
    return scores


def summary(scores):
    yield ["metric", "method", *(f"seed_{s}" for s in SEEDS), "mean", "sample_sd"]
    for (metric, method), values in scores.items():
        yield [metric, method, *(f"{v:.3f}" for v in values),
               f"{mean(values):.3f}", f"{stdev(values):.6f}"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--runs", type=Path, help="Root containing all evaluation runs and controls")
    source.add_argument("--single", type=Path, help="Report family scores for one evaluation run")
    source.add_argument("--counts", type=Path, help="Family counts CSV, requires --paired")
    parser.add_argument("--paired", type=Path, help="Paired control counts CSV")
    parser.add_argument("--check", type=Path, help="Compare with a previous summary CSV")
    args = parser.parse_args()
    if bool(args.counts) != bool(args.paired):
        parser.error("Use --counts and --paired together")
    try:
        if args.single or args.runs:
            scores = replay_scores(args.single or args.runs, single=bool(args.single))
        else:
            scores = collect_scores(*csv_counts(args.counts, args.paired))
        if args.check:
            with args.check.open(encoding="utf-8", newline="") as stream:
                if list(csv.reader(stream)) != list(summary(scores)):
                    parser.error("Seed scores differ from the supplied summary")
            print("Lean seed scores verified.")
        else:
            csv.writer(sys.stdout, lineterminator="\n").writerows(summary(scores))
    except KeyError as exc:
        parser.error(f"Missing field or evaluation cell {exc}")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
