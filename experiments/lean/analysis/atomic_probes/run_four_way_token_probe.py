"""Prepare distractor-free prompts and fit frozen-representation probes."""
import argparse
from pathlib import Path
import sys

if sys.platform == "win32":
    import numpy
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / name) for name in (
    "s5_lean_circuit/scripts", "s5_lean_circuit/src", "s2_hypernet/src")]
from four_way_token_probe.experiment import ROUTES, load_config, fit_and_score, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("clean", "run"))
    parser.add_argument("--run-dir", type=Path, default=Path("runs/lean"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--route", choices=ROUTES, action="append")
    args = parser.parse_args()
    if args.action == "clean":
        prepare(args.run_dir / "data")
        return
    cfg = load_config(ROOT / "s5_lean_circuit/configs/four_way_token_probe_v2.json")
    for route in args.route or ROUTES[:3]:
        fit_and_score(cfg, route, args.run_dir, torch.device(args.device))


if __name__ == "__main__":
    main()
