"""Run the Lean benchmark in dependency order from a fresh workspace."""
from __future__ import annotations

import argparse
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.lean.evaluation.summarize import COMPOSITIONS, CONTROLS, METHODS
from experiments.run import DEFAULT_WORKSPACE

TRAIN = "training/train.py"
PREPARE = "circuits/prepare.py"
EVALUATE = "evaluation/fresh_eval.py"
GENERATE = "evaluation/generate.py"
STAGES = ("data", "base", "features", "train", "evaluate")


def commands(stage, run_dir, device):
    training = ["--device", device] if device else []
    if stage == "smoke":
        yield [GENERATE, "--smoke"]
        for method, mode, extra in [("Base", "base", []),
                                    ("Direct SFT", "composition", ["--held-out", "T_and_or"])]:
            yield [TRAIN, "--method", method, "--stage", mode, *extra, "--smoke", "--device", "cpu"]
    elif stage == "data":
        yield [GENERATE]
    elif stage == "base":
        yield [TRAIN, "--stage", "base", "--method", "Base", *training]
    elif stage == "features":
        for action in ("traces", "transcoders", "vectors"):
            yield [PREPARE, action, *training]
        yield ["analysis/hidden/prepare_hidden397.py", *training]
    elif stage == "train":
        for method in METHODS:
            yield [TRAIN, "--stage", "atomic", "--method", method, *training]
        for fold in COMPOSITIONS:
            for method in ("Direct SFT", *METHODS):
                yield [TRAIN, "--method", method, "--stage", "composition", "--held-out", fold, *training]
            yield [TRAIN, "--method", "C-HyperNet", "--stage", "batch_shuffle", "--held-out", fold, *training]
    elif stage == "evaluate":
        def evaluate(mode, method, fold="", control="matched"):
            folder = run_dir / "evaluation" / mode / method.lower().replace(" ", "_")
            folder = folder / (fold or "all") / control
            return [EVALUATE, "--method", method, "--stage", mode, "--control", control,
                    "--output", str(folder), *(["--held-out", fold] if fold else []), *training]
        for method in ("Base", *METHODS):
            for mode in ("atomic", "zero_shot"):
                yield evaluate(mode, method)
        for fold in COMPOSITIONS:
            for method in ("Direct SFT", *METHODS):
                yield evaluate("composition", method, fold)
            for control in CONTROLS:
                yield evaluate("composition", "C-HyperNet", fold, control)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "all", *STAGES))
    parser.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--plan", action="store_true", help="Print the commands without executing them")
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    run_dir = (workspace / (args.run_dir or ("runs/check" if args.stage == "smoke" else "runs/lean"))).resolve()
    if run_dir.is_relative_to(ROOT) and not run_dir.is_relative_to(DEFAULT_WORKSPACE):
        parser.error("Use a run directory outside the checkout or within the default workspace")
    for stage in STAGES if args.stage == "all" else [args.stage]:
        for script, *flags in commands(stage, run_dir, args.device):
            cmd = [sys.executable, "experiments/run.py", "--workspace", str(workspace),
                   "experiments/lean/" + script, "--run-dir", str(run_dir), *flags]
            print(shlex.join(cmd), file=sys.stderr, flush=True)
            if not args.plan:
                subprocess.run(cmd, cwd=ROOT, check=True)
    if args.stage in ("evaluate", "all"):
        cmd = [sys.executable, "experiments/lean/evaluation/summarize.py",
               "--runs", str(run_dir / "evaluation")]
        print(shlex.join(cmd), file=sys.stderr, flush=True)
        if not args.plan:
            subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
