from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch


S3_ROOT = Path(__file__).resolve().parents[1]
HC_ROOT = S3_ROOT.parent
os.environ.setdefault("HC_ROOT", str(HC_ROOT))
sys.path.insert(0, str(S3_ROOT / "src"))

from s3circuit.nvarc_transcoder.config import load_config
from s3circuit.nvarc_transcoder.validation import validate_candidate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate one NVARC transcoder candidate with true MLP replacement."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--chunk_size", type=int, default=128)
    parser.add_argument("--progress_every", type=int, default=25)
    parser.add_argument(
        "--native_reference",
        action="store_true",
        help="Evaluate immutable public weights with their native local Qwen3-4B.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    def progress(value: dict[str, object]) -> None:
        print(json.dumps(value, sort_keys=True), flush=True)

    result = validate_candidate(
        config,
        layer=args.layer,
        snapshot=args.snapshot,
        output_dir=args.output_dir,
        device=torch.device(args.device),
        chunk_size=args.chunk_size,
        progress_every=args.progress_every,
        progress=progress,
        native_reference=args.native_reference,
    )
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
