from __future__ import annotations

# ruff: noqa: E402 - standalone server script resolves repo-local packages first

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

S3_ROOT = Path(__file__).resolve().parents[1]
HC_ROOT = S3_ROOT.parent
os.environ.setdefault("HC_ROOT", str(HC_ROOT))
sys.path.insert(0, str(S3_ROOT / "src"))

from s3circuit.nvarc_circuit.config import (
    MANIFEST_DATA_CONTRACTS,
    OUTSIDE_B0_DATA_CONTRACT,
    OUTSIDE_B1_DATA_CONTRACT,
    OUTSIDE_UNION_DATA_CONTRACT,
    REARC8_DATA_CONTRACT,
    REARC8_SUBSET_DATA_CONTRACTS,
    load_config,
)
from s3circuit.nvarc_circuit.identity import (
    model_identity_from_base_identity,
    sha256_file,
    tokenizer_identity_from_base_identity,
)
from s3circuit.nvarc_circuit.storage import write_json_atomic
from s3circuit.nvarc_circuit.rearc8_contract import (
    load_and_validate_dataset_manifest,
    load_and_validate_lr_policy,
)
from s3circuit.nvarc_circuit.outside_contract import (
    load_and_validate_dataset_manifest as load_and_validate_outside_manifest,
    load_and_validate_lr_policy as load_and_validate_outside_lr_policy,
)
from s3circuit.nvarc_circuit.transcoder_adapter import (
    build_codecircuit_transcoder_set,
    load_canonical_bank,
)
from s3circuit.nvarc_transcoder.identity import load_or_create_base_identity


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fail-closed Stage-B asset and optional TL bridge preflight."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--write-policy", type=Path,
                        help="Write a local extraction policy after loading the verified bridge")
    parser.add_argument("--materialization-limit", type=int,
                        help="Upper bound on bytes for a dense selected-node buffer")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--load_bridge", action=argparse.BooleanOptionalAction, default=False
    )
    return parser.parse_args()


def _emit(phase: str, status: str, *, started_at: float, **details: object) -> None:
    print(
        json.dumps(
            {
                "phase": phase,
                "status": status,
                "elapsed_seconds": round(time.monotonic() - started_at, 3),
                **details,
            },
            sort_keys=True,
        ),
        flush=True,
    )


def main() -> None:
    args = parse_args()
    started_at = time.monotonic()
    config = load_config(args.config)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    _emit("base_identity", "starting", started_at=started_at)
    base_identity = load_or_create_base_identity(
        config.stage_a_config,
        destination=output.parent / "base_identity.json",
        allow_hc_root_mount_alias=True,
    )
    _emit("base_identity", "complete", started_at=started_at)
    lr_policy_path = Path(config.stage_a.production_lr_policy).resolve()
    _emit("production_lr_policy", "starting", started_at=started_at)
    lr_policy = json.loads(lr_policy_path.read_text(encoding="utf-8"))
    is_outside = config.data.contract in {
        OUTSIDE_UNION_DATA_CONTRACT,
        OUTSIDE_B0_DATA_CONTRACT,
        OUTSIDE_B1_DATA_CONTRACT,
    }
    if config.data.contract in {REARC8_DATA_CONTRACT, *REARC8_SUBSET_DATA_CONTRACTS}:
        policy_identity = load_and_validate_lr_policy(
            lr_policy_path,
            expected_config_sha256=config.stage_a_config.semantic_sha256,
            stage_a_config=config.stage_a_config,
        )
    elif is_outside:
        policy_identity = load_and_validate_outside_lr_policy(
            lr_policy_path,
            expected_config_sha256=config.stage_a_config.semantic_sha256,
            stage_a_config=config.stage_a_config,
        )
    else:
        if (
            lr_policy.get("format") != "nvarc_transcoder_production_lr_policy_v2"
            or lr_policy.get("status") != "complete"
            or int(lr_policy.get("num_layers", -1)) != 36
        ):
            raise ValueError(
                "Stage-A production LR policy is incomplete or incompatible"
            )
        policy_identity = {
            "format": str(lr_policy["format"]),
            "layers": 36,
            "sha256": sha256_file(lr_policy_path),
        }
    _emit(
        "production_lr_policy",
        "complete",
        started_at=started_at,
        policy_format=policy_identity["format"],
        layers=policy_identity["layers"],
    )
    dataset_manifest = None
    if config.data.contract in MANIFEST_DATA_CONTRACTS:
        _emit("dataset_manifest", "starting", started_at=started_at)
        dataset_manifest = (
            load_and_validate_outside_manifest(
                config.data.manifest_path,
                selected_sources=config.data.source_names,
            )
            if is_outside
            else load_and_validate_dataset_manifest(config.data.manifest_path)
        )
        _emit(
            "dataset_manifest",
            "complete",
            started_at=started_at,
            manifest_sha256=dataset_manifest["sha256"],
        )
    _emit("canonical_transcoders", "starting", started_at=started_at, layers=36)
    bank = load_canonical_bank(
        config.stage_a.canonical_export_manifest,
        stage_a_config=config.stage_a_config,
        progress=lambda details: _emit(
            "canonical_transcoders",
            "layer_complete",
            started_at=started_at,
            **details,
        ),
    )
    _emit("canonical_transcoders", "complete", started_at=started_at, layers=36)
    bridge_manifest = None
    if args.load_bridge:
        from s3circuit.nvarc_circuit.tl_bridge import build_local_qwen3_replacement_model
        _emit("qwen3_tl_bridge", "starting", started_at=started_at)
        device = torch.device(args.device)
        transcoders = build_codecircuit_transcoder_set(bank, device=device)
        bridge = build_local_qwen3_replacement_model(
            checkpoint=config.stage_a_config.base.hf_checkpoint,
            tokenizer_path=config.stage_a_config.base.tokenizer,
            transcoders=transcoders,
            device=device,
            manifest_path=output.parent / "tl_conversion_manifest.json",
        )
        bridge_manifest = bridge.manifest["semantic_sha256"]
        _emit(
            "qwen3_tl_bridge",
            "complete",
            started_at=started_at,
            bridge_manifest_sha256=bridge_manifest,
        )
    result = {
        "format": "nvarc_rearc_circuit_preflight_v1",
        "status": "pass",
        "config_sha256": config.semantic_sha256,
        "model_identity_sha256": model_identity_from_base_identity(base_identity),
        "tokenizer_identity_sha256": tokenizer_identity_from_base_identity(
            base_identity
        ),
        "production_lr_policy_sha256": sha256_file(lr_policy_path),
        "production_lr_policy_format": policy_identity["format"],
        "production_lr_policy_config_sha256": lr_policy.get("config_sha256"),
        "accepted_stage_a_config_sha256": policy_identity.get(
            "accepted_config_sha256",
            [config.stage_a_config.semantic_sha256],
        ),
        "canonical_export_manifest_sha256": sha256_file(
            config.stage_a.canonical_export_manifest
        ),
        "data_contract": config.data.contract,
        "dataset_manifest_sha256": (
            dataset_manifest["sha256"] if dataset_manifest is not None else None
        ),
        "transcoder_identity_sha256": bank.identity_sha256,
        "layers": len(bank.layers),
        "bridge_loaded": bool(args.load_bridge),
        "bridge_manifest_sha256": bridge_manifest,
        "elapsed_seconds": round(time.monotonic() - started_at, 3),
    }
    write_json_atomic(output, result)
    if args.write_policy:
        from dataclasses import asdict
        from s3circuit.nvarc_circuit.policy import WorkspacePolicy, REARC8_V4_NUMERICS_BACKEND

        if not args.load_bridge or not bridge_manifest or len(bank.layers) != 36:
            raise ValueError("--write-policy requires --load_bridge and a complete transcoder bank")
        if args.materialization_limit is None or args.materialization_limit < 1:
            raise ValueError("Supply a positive --materialization-limit")
        policy = WorkspacePolicy(
            config_sha256=config.semantic_sha256,
            model_identity_sha256=result["model_identity_sha256"],
            tokenizer_identity_sha256=result["tokenizer_identity_sha256"],
            transcoder_identity_sha256=bank.identity_sha256,
            backend_identity=config.attribution.backend,
            operator_identity=config.attribution.operator,
            generation_batch_size=8,
            row_batch_size=config.attribution.row_batch_size,
            compute_microbatch_policy="replay_length_buckets_v1",
            compute_microbatch_cap=config.attribution.row_batch_size,
            feature_budget=8192, update_interval=config.attribution.attribute_update_interval,
            node_threshold=0.8, edge_threshold=0.98,
            path_epsilon=config.attribution.path_epsilon,
            diagnostic_atol=0.0, diagnostic_rtol=0.0,
            max_node_selected_dense_bytes=args.materialization_limit,
            gate_sha256={"stage_b_preflight": sha256_file(output),
                         "bridge_manifest": bridge_manifest},
            numerics_backend=REARC8_V4_NUMERICS_BACKEND,
        )
        policy.validate(config)
        write_json_atomic(args.write_policy, {"format": policy.format, **asdict(policy),
                                             "policy_sha256": policy.semantic_sha256})
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
