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

from s3circuit.nvarc_transcoder.config import load_config  # noqa: E402
from s3circuit.nvarc_transcoder.export import (  # noqa: E402
    export_selected_candidate,
    finalize_exports,
)
from s3circuit.nvarc_transcoder.selection import compare_selected_runs  # noqa: E402
from s3circuit.nvarc_transcoder.traces import write_json_atomic  # noqa: E402


RUN_IDS = ("union_lr5e6", "union_lr1e5", "union_lr2e5")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(
            "s3_circuit/configs/nvarc_transcoder/rearc8_union_fast128_v1.yaml"
        ),
    )
    parser.add_argument(
        "--profile_output_root",
        type=Path,
        default=HC_ROOT
        / "outputs/nvarc/circuit_stage_a/rearc8_union_fast128/transcoders/frozen_v1",
    )
    parser.add_argument("--bootstrap_samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=24)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    root = args.profile_output_root.resolve()
    comparisons = root / "lr_comparisons"
    canonical = root / "canonical"
    comparisons.mkdir(parents=True, exist_ok=True)
    canonical.mkdir(parents=True, exist_ok=True)
    policy_layers = []

    for layer in range(config.model.num_layers):
        selections = [
            root / "runs" / run_id / f"layer_{layer:02d}" / "selection.json"
            for run_id in RUN_IDS
        ]
        for path in selections:
            if not path.is_file():
                raise FileNotFoundError(f"Missing completed LR selection: {path}")
        comparison_path = comparisons / f"layer_{layer:02d}.json"
        comparison = compare_selected_runs(
            selections,
            output_path=comparison_path,
            bootstrap_samples=args.bootstrap_samples,
            seed=args.seed,
        )
        winner = str(comparison["recommended"]["run_id"])
        winning_selection = (
            root / "runs" / winner / f"layer_{layer:02d}" / "selection.json"
        )
        destination = canonical / f"layer_{layer:02d}"
        if destination.exists() and not (destination / "COMPLETE").is_file():
            raise FileExistsError(
                f"Incomplete canonical output must be preserved and inspected: {destination}"
            )
        if not (destination / "COMPLETE").is_file():
            export_selected_candidate(
                config,
                selection_path=winning_selection,
                destination=destination,
            )
        policy_layers.append(
            {
                "layer": layer,
                "run_id": winner,
                "learning_rate": comparison["recommended"]["learning_rate"],
                "selection": str(winning_selection),
                "comparison": str(comparison_path),
            }
        )

    policy = {
        "format": "nvarc_rearc8_union_fast128_lr_policy_v1",
        "config_sha256": config.semantic_sha256,
        "candidate_run_ids": list(RUN_IDS),
        "layers": policy_layers,
        "status": "complete",
    }
    write_json_atomic(root / "production_lr_policy.json", policy)
    manifest = finalize_exports(
        config,
        canonical_root=canonical,
        output_path=root / "transcoder_manifest.json",
    )
    print(
        json.dumps(
            {
                "policy": str(root / "production_lr_policy.json"),
                "manifest": str(root / "transcoder_manifest.json"),
                "layers": manifest["num_layers"],
                "status": "complete",
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
