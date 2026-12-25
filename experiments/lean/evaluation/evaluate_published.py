"""Check generated suite definitions or run the Lean evaluator."""
import argparse
import os
from pathlib import Path
import sys


def main():
    from summarize import SEEDS, ATOMIC, COMPOSITIONS
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--workspace", type=Path)
    args, rest = parser.parse_known_args()
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    from run import prepare_workspace, run_with_diagnostics
    workspace = prepare_workspace(args.workspace)
    if args.check:
        if rest:
            parser.error("--check only checks the definitions. Supply --workspace if needed.")
        sys.path.insert(0, str(workspace / "s5_lean_circuit/src"))
        from s5_lean_circuit.generate import suite_base
        from s5_lean_circuit.protocol import ALL_TASKS
        offsets = sorted(suite_base(s, n) for s in SEEDS for n in (1, 2))
        if len(offsets) != 10 or any(b - a < 3 * 4500 for a, b in zip(offsets, offsets[1:])):
            raise ValueError("Evaluation seed ranges overlap")
        if tuple(ATOMIC + COMPOSITIONS) != ALL_TASKS:
            raise ValueError("Generator and scoring families differ")
        print("Checked definitions for ten suites of nine families. No model or data loaded.")
        return 0
    env = dict(os.environ, PYTHONHASHSEED="42", HC_ROOT=str(workspace))
    env["PYTHONPATH"] = os.pathsep.join([str(workspace / d / "src") for d in
                                      ("s5_lean_circuit", "s2_hypernet")]+[env.get("PYTHONPATH", "")])
    return run_with_diagnostics([sys.executable, "-m", "s5_lean_circuit.fresh_eval", *rest],
                                env=env, cwd=workspace)


if __name__ == "__main__":
    sys.exit(main())
