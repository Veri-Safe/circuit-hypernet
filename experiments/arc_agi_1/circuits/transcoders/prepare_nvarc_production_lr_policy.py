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

from s3circuit.nvarc_transcoder.config import load_config
from s3circuit.nvarc_transcoder.production import (
    AUDIT_RUN_BY_LEARNING_RATE,
    SENTINEL_LAYERS,
    build_production_lr_policy,
    resolve_snapshot_bound_policy_identity,
)
from s3circuit.nvarc_transcoder.selection import compare_selected_runs
from s3circuit.nvarc_transcoder.snapshot import (
    load_snapshot_manifest,
    load_snapshot_profile,
)
from s3circuit.nvarc_transcoder.traces import write_json_atomic


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the audited per-layer LR policy for the 36-layer run."
    )
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--default_learning_rate", type=float, required=True)
    parser.add_argument(
        "--audited_learning_rates",
        help=(
            "Comma-separated LR subset with completed audits. Defaults to every "
            "configured candidate."
        ),
    )
    parser.add_argument("--comparison_root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bootstrap_samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=24)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    profile = load_snapshot_profile(args.profile)
    config = load_config(profile.base_config)
    snapshot_manifest = load_snapshot_manifest(profile.snapshot_root)
    policy_identity = resolve_snapshot_bound_policy_identity(
        snapshot_manifest,
        profile_sha256=profile.semantic_sha256,
    )
    output_root = Path(profile.output_root).resolve()
    comparison_root = (
        args.comparison_root.resolve()
        if args.comparison_root is not None
        else output_root / "lr_audit_comparisons"
    )
    output_path = (
        args.output.resolve()
        if args.output is not None
        else output_root / "production_lr_policy.json"
    )
    comparison_root.mkdir(parents=True, exist_ok=True)

    configured_learning_rates = tuple(config.training.learning_rate_candidates)
    audited_learning_rates = (
        configured_learning_rates
        if args.audited_learning_rates is None
        else tuple(
            float(item.strip())
            for item in args.audited_learning_rates.split(",")
            if item.strip()
        )
    )
    comparisons = {}
    run_ids = [
        AUDIT_RUN_BY_LEARNING_RATE[float(learning_rate)]
        for learning_rate in audited_learning_rates
    ]
    for layer in SENTINEL_LAYERS:
        selections = [
            output_root / "runs" / run_id / f"layer_{layer:02d}" / "selection.json"
            for run_id in run_ids
        ]
        missing = [str(path) for path in selections if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                f"Layer {layer} is missing completed LR-audit selections: {missing}"
            )
        comparison_path = comparison_root / f"layer_{layer:02d}.json"
        comparisons[layer] = compare_selected_runs(
            selections,
            output_path=comparison_path,
            bootstrap_samples=args.bootstrap_samples,
            seed=args.seed,
        )

    policy = build_production_lr_policy(
        config_sha256=policy_identity["config_sha256"],
        profile_sha256=policy_identity["profile_sha256"],
        num_layers=config.model.num_layers,
        learning_rate_candidates=configured_learning_rates,
        audited_learning_rate_candidates=audited_learning_rates,
        default_learning_rate=args.default_learning_rate,
        comparisons=comparisons,
    )
    write_json_atomic(output_path, policy)
    print(json.dumps({**policy, "output": str(output_path)}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
