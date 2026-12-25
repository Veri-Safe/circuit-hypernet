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

from s3circuit.nvarc_transcoder.config import (
    OUTSIDE_UNION_FORMAT_VERSION,
    UNION_FORMAT_VERSION,
    expected_train_generation_modes,
    load_config,
)
from s3circuit.nvarc_transcoder.identity import (
    LEGACY_TRACE_CODE_CONTRACTS,
    TRACE_GENERATION_CONTRACT,
    inspect_dataset,
    load_or_create_base_identity,
    package_code_identity,
    semantic_sha256,
)
from s3circuit.nvarc_transcoder.traces import inspect_trace_root, write_json_atomic


SHARED_TRACE_MANIFEST_KEYS = (
    "split",
    "num_shards",
    "config_sha256",
    "base_identity_sha256",
    "dataset",
    "token_contract",
    "generation",
)


def validate_shared_shard_identities(
    shard_manifests: list[dict[str, object]],
    *,
    current_code_identity: dict[str, object],
) -> dict[str, object]:
    if not shard_manifests:
        raise ValueError("No trace shard manifests were provided")
    reference = {
        key: shard_manifests[0].get(key) for key in SHARED_TRACE_MANIFEST_KEYS
    }
    for value in shard_manifests[1:]:
        mismatches = {
            key: {"expected": reference[key], "actual": value.get(key)}
            for key in SHARED_TRACE_MANIFEST_KEYS
            if value.get(key) != reference[key]
        }
        if mismatches:
            raise ValueError(f"Trace shards have mixed identities: {mismatches}")
    current_sha = current_code_identity.get("sha256")
    if not isinstance(current_sha, str) or len(current_sha) != 64:
        raise ValueError("Current trace code identity is not a SHA256")
    for manifest in shard_manifests:
        value = manifest.get("code_identity")
        if not isinstance(value, dict):
            raise ValueError("Trace shard is missing code_identity")
        code_sha = value.get("sha256")
        if not isinstance(code_sha, str) or len(code_sha) != 64:
            raise ValueError("Trace shard code_identity is not a SHA256")
        if code_sha == current_sha:
            if value != current_code_identity:
                raise ValueError(
                    "Trace shard code_identity does not match the current identity"
                )
            continue
        if LEGACY_TRACE_CODE_CONTRACTS.get(code_sha) != TRACE_GENERATION_CONTRACT:
            raise ValueError(
                "Trace shard code_identity is not the current or an audited "
                f"legacy identity: {code_sha}"
            )
    return reference


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Finalize one complete NVARC trace root.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation"), required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.split == "train":
        root = Path(config.traces.train_root).resolve()
        path = config.data.train_path
        expected = (
            config.data.expected_train_rows,
            config.data.expected_train_puzzles,
            config.data.expected_train_events,
        )
    else:
        root = Path(config.traces.validation_root).resolve()
        path = config.data.validation_path
        expected = (
            config.data.expected_validation_rows,
            config.data.expected_validation_puzzles,
            config.data.expected_validation_events,
        )
    _dataset, dataset_identity = inspect_dataset(
        path,
        expected_rows=expected[0],
        expected_puzzles=expected[1],
        expected_events=expected[2],
        expected_generation_modes=(
            expected_train_generation_modes(config.format_version)
            if config.format_version
            in {UNION_FORMAT_VERSION, OUTSIDE_UNION_FORMAT_VERSION}
            and args.split == "train"
            else None
        ),
    )
    shard_manifests = []
    for shard_dir in sorted(root.glob("shard-*-of-*")):
        manifest_path = shard_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Trace shard manifest is missing: {manifest_path}")
        value = json.loads(manifest_path.read_text(encoding="utf-8"))
        if value.get("status") != "complete" or value.get("split") != args.split:
            raise ValueError(f"Trace shard is not complete: {manifest_path}")
        shard_manifests.append(value)
    if not shard_manifests:
        raise FileNotFoundError(f"No shard manifests found under {root}")
    code_identity = package_code_identity()
    reference = validate_shared_shard_identities(
        shard_manifests, current_code_identity=code_identity
    )
    num_shards = {int(item["num_shards"]) for item in shard_manifests}
    shard_ids = {int(item["shard_id"]) for item in shard_manifests}
    if len(num_shards) != 1 or shard_ids != set(range(next(iter(num_shards)))):
        raise ValueError("Trace shard manifest coverage is incomplete or mixed")
    inspected = inspect_trace_root(
        root, expected_rows=expected[0], expected_events=expected[2]
    )
    base_identity = load_or_create_base_identity(
        config, destination=Path(config.model.output_root) / "base_identity.json"
    )
    base_identity_sha256 = semantic_sha256(base_identity)
    current_identity = {
        "config_sha256": config.semantic_sha256,
        "base_identity_sha256": base_identity_sha256,
        "dataset": dataset_identity,
        "code_identity": code_identity,
    }
    current_mismatches = {
        key: {"shards": reference[key], "current": current_value}
        for key, current_value in current_identity.items()
        if key != "code_identity" and reference[key] != current_value
    }
    if current_mismatches:
        raise ValueError(
            "Current code/config/model/dataset identity changed after shard "
            f"generation: {current_mismatches}"
        )
    manifest = {
        **inspected,
        "split": args.split,
        "config_sha256": config.semantic_sha256,
        "base_identity_sha256": base_identity_sha256,
        "code_identity": code_identity,
        "code_compatibility": shard_manifests[0].get("code_compatibility"),
        "dataset": dataset_identity,
        "num_shards": next(iter(num_shards)),
        "generation": shard_manifests[0]["generation"],
        "token_contract": shard_manifests[0]["token_contract"],
        "status": "complete",
    }
    write_json_atomic(root / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
