from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


S3_ROOT = Path(__file__).resolve().parents[1]
HC_ROOT = S3_ROOT.parent
os.environ.setdefault("HC_ROOT", str(HC_ROOT))
sys.path.insert(0, str(S3_ROOT / "src"))

from s3circuit.nvarc_transcoder.selection import select_candidate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select one layer candidate with the paired one-SE rule."
    )
    parser.add_argument("--validation_root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap_samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=24)
    parser.add_argument(
        "--retention_root",
        type=Path,
        default=None,
        help="Stable raw-best/runner-up directory, preferably on the same filesystem.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summaries = [
        args.validation_root / f"p{percent:03d}" / "summary.json"
        for percent in range(0, 101, 10)
    ]
    result = select_candidate(
        summaries,
        output_path=args.output,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
        retention_root=args.retention_root,
    )
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
