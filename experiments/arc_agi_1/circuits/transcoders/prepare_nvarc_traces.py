from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


S3_ROOT = Path(__file__).resolve().parents[1]
HC_ROOT = S3_ROOT.parent
os.environ.setdefault("HC_ROOT", str(HC_ROOT))
sys.path.insert(0, str(S3_ROOT / "src"))
sys.path.insert(0, str(HC_ROOT / "s1_lora_sft" / "src"))

from s3circuit.nvarc_transcoder.activations import load_frozen_step399
from s3circuit.nvarc_transcoder.config import (
    OUTSIDE_UNION_FORMAT_VERSION,
    UNION_FORMAT_VERSION,
    expected_train_generation_modes,
    load_config,
)
from s3circuit.nvarc_transcoder.identity import (
    inspect_dataset,
    load_or_create_base_identity,
    package_code_identity,
    semantic_sha256,
    trace_resume_compatibility_is_audited,
    trace_resume_code_compatibility,
)
from s3circuit.nvarc_transcoder.traces import (
    build_trace_for_row,
    completed_indices,
    contiguous_shard_bounds,
    recover_incomplete_trace_artifacts,
    verify_token_contract,
    write_failures,
    write_json_atomic,
    write_trace_file,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate one contiguous shard of frozen NVARC Qwen traces."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation"), required=True)
    parser.add_argument("--shard_id", type=int, required=True)
    parser.add_argument("--num_shards", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--progress_every", type=int, default=10)
    parser.add_argument(
        "--rows_per_file",
        type=int,
        default=None,
        help="Override the config chunk size so short shards checkpoint more often.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.split == "train":
        dataset_path = config.data.train_path
        expected_rows = config.data.expected_train_rows
        expected_puzzles = config.data.expected_train_puzzles
        expected_events = config.data.expected_train_events
        trace_root = Path(config.traces.train_root).resolve()
    else:
        dataset_path = config.data.validation_path
        expected_rows = config.data.expected_validation_rows
        expected_puzzles = config.data.expected_validation_puzzles
        expected_events = config.data.expected_validation_events
        trace_root = Path(config.traces.validation_root).resolve()
    rows_per_file = (
        args.rows_per_file
        if args.rows_per_file is not None
        else config.traces.rows_per_file
    )
    if rows_per_file <= 0:
        raise ValueError("rows_per_file must be positive")
    is_cost_balanced_union = config.format_version in {
        UNION_FORMAT_VERSION,
        OUTSIDE_UNION_FORMAT_VERSION,
    }
    dataset, dataset_identity = inspect_dataset(
        dataset_path,
        expected_rows=expected_rows,
        expected_puzzles=expected_puzzles,
        expected_events=expected_events,
        expected_generation_modes=(
            expected_train_generation_modes(config.format_version)
            if is_cost_balanced_union and args.split == "train"
            else None
        ),
    )
    base_identity = load_or_create_base_identity(
        config, destination=Path(config.model.output_root) / "base_identity.json"
    )
    start, end = contiguous_shard_bounds(len(dataset), args.shard_id, args.num_shards)
    if is_cost_balanced_union and args.split == "train":
        if args.num_shards != 240:
            raise ValueError("Fast128 union train traces require exactly 240 shards")
        mismatched_assignments = [
            dataset_index
            for dataset_index in range(start, end)
            if int(dataset[dataset_index]["trace_shard_id"]) != args.shard_id
        ]
        if mismatched_assignments:
            raise ValueError(
                "Union dataset order no longer matches its cost-balanced shard "
                f"assignment: {mismatched_assignments[:10]}"
            )
    shard_dir = trace_root / f"shard-{args.shard_id:05d}-of-{args.num_shards:05d}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    base_identity_sha256 = semantic_sha256(base_identity)
    code_identity = package_code_identity()
    resume_identity = {
        "format": "nvarc_generated_trace_resume_identity_v1",
        "split": args.split,
        "shard_id": args.shard_id,
        "num_shards": args.num_shards,
        "start": start,
        "end": end,
        "config_sha256": config.semantic_sha256,
        "base_identity_sha256": base_identity_sha256,
        "code_identity_sha256": code_identity["sha256"],
        "dataset": dataset_identity,
        "generation": (
            {
                "decoder": "constrained_greedy",
                "max_new_tokens_per_event": config.traces.max_new_tokens,
                "row_mode_dispatch": "cumulative_or_final_only_gold_prefix_v1",
                "gold_assistant_outputs_used": "demonstration_prefix_only",
                "dataset_generation_mode_rows": dataset_identity[
                    "generation_mode_rows"
                ],
            }
            if is_cost_balanced_union and args.split == "train"
            else {
                "decoder": "constrained_greedy",
                "max_new_tokens_per_event": config.traces.max_new_tokens,
                "gold_assistant_outputs_used": False,
                "cumulative_row_trace": True,
            }
        ),
    }
    resume_identity_path = shard_dir / "resume_identity.json"
    compatibility_path = shard_dir / "resume_compatibility.json"
    code_compatibility = None
    existing_artifacts = sorted(shard_dir.glob("chunk-*"))
    if existing_artifacts:
        if not resume_identity_path.is_file():
            raise ValueError(
                "Existing trace chunks have no resume identity; refusing to mix "
                "artifacts produced by unknown code"
            )
        existing_resume_identity = json.loads(
            resume_identity_path.read_text(encoding="utf-8")
        )
        code_compatibility = trace_resume_code_compatibility(
            existing_resume_identity, resume_identity
        )
        if code_compatibility is not None:
            if compatibility_path.is_file():
                persisted = json.loads(
                    compatibility_path.read_text(encoding="utf-8")
                )
                if not trace_resume_compatibility_is_audited(
                    persisted, code_compatibility
                ):
                    raise ValueError(
                        "Persisted trace resume compatibility no longer matches "
                        "the current code identity"
                    )
                if persisted != code_compatibility:
                    write_json_atomic(compatibility_path, code_compatibility)
            else:
                write_json_atomic(compatibility_path, code_compatibility)
            print(
                json.dumps(
                    {
                        "phase": "resume_code_compatibility",
                        "shard_id": args.shard_id,
                        **code_compatibility,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
    else:
        write_json_atomic(resume_identity_path, resume_identity)
    if args.resume:
        removed = recover_incomplete_trace_artifacts(shard_dir)
        if removed:
            print(
                json.dumps(
                    {
                        "phase": "resume_recovery",
                        "shard_id": args.shard_id,
                        "removed_incomplete_artifacts": list(removed),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
    else:
        existing = sorted(str(path) for path in shard_dir.glob("chunk-*"))
        if existing:
            raise FileExistsError(
                f"--no-resume refuses existing trace artifacts: {existing}"
            )
    already_done = completed_indices(shard_dir) if args.resume else set()
    outside = {index for index in already_done if not start <= index < end}
    if outside:
        raise ValueError(f"Trace shard contains indices outside its assignment: {outside}")

    device = __import__("torch").device(args.device)
    model, tokenizer = load_frozen_step399(
        config.base.hf_checkpoint, config.base.tokenizer, device=device
    )
    token_contract = verify_token_contract(tokenizer, model)

    records = []
    failures = []
    generation_started = time.perf_counter()
    generated_rows = 0
    generated_events = 0
    generated_tokens = 0

    def flush() -> None:
        if not records:
            return
        first = records[0].dataset_index
        last = records[-1].dataset_index
        path = shard_dir / f"chunk-{first:06d}-{last:06d}.safetensors"
        if path.exists() or Path(str(path) + ".done").exists():
            raise FileExistsError(f"Refusing to overwrite a trace chunk: {path}")
        write_trace_file(path, tuple(records))
        records.clear()

    for dataset_index in range(start, end):
        if dataset_index in already_done:
            flush()
            continue
        try:
            record = build_trace_for_row(
                dataset[dataset_index],
                dataset_index=dataset_index,
                model=model,
                tokenizer=tokenizer,
                token_contract=token_contract,
                max_new_tokens=config.traces.max_new_tokens,
                max_sequence_length=config.data.max_sequence_length,
                device=device,
            )
            records.append(record)
            generated_rows += 1
            generated_events += len(record.events)
            generated_tokens += len(record.input_ids)
            if len(records) >= rows_per_file:
                flush()
        except Exception as error:
            # Keep chunk index ranges contiguous so a later successful retry of
            # this row sorts between the surrounding completed chunks.
            flush()
            failure = {
                "dataset_index": dataset_index,
                "puzzle_name": dataset[dataset_index].get("puzzle_name"),
                "error_type": type(error).__name__,
                "error": str(error),
            }
            failures.append(failure)
            write_failures(shard_dir / "failures.jsonl", failures)
            print(
                json.dumps(
                    {"phase": "trace_generation_failed", **failure},
                    sort_keys=True,
                ),
                file=sys.stderr,
                flush=True,
            )
            raise
        complete = dataset_index - start + 1
        if args.progress_every > 0 and complete % args.progress_every == 0:
            elapsed = time.perf_counter() - generation_started
            rows_per_second = generated_rows / max(elapsed, 1e-9)
            remaining_rows = max(0, end - start - len(already_done) - generated_rows)
            print(
                json.dumps(
                    {
                        "phase": "trace_generation",
                        "split": args.split,
                        "shard_id": args.shard_id,
                        "assigned_rows": end - start,
                        "scanned_rows": complete,
                        "generated_rows_this_session": generated_rows,
                        "generated_events_this_session": generated_events,
                        "serialized_tokens_this_session": generated_tokens,
                        "failures": len(failures),
                        "elapsed_seconds": elapsed,
                        "rows_per_second": rows_per_second,
                        "estimated_remaining_seconds": (
                            remaining_rows / max(rows_per_second, 1e-9)
                        ),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
    flush()
    write_failures(shard_dir / "failures.jsonl", failures)
    completed = completed_indices(shard_dir)
    assigned = set(range(start, end))
    missing = sorted(assigned - completed)
    manifest = {
        "format": "nvarc_generated_trace_shard_manifest_v1",
        "split": args.split,
        "shard_id": args.shard_id,
        "num_shards": args.num_shards,
        "start": start,
        "end": end,
        "assigned_rows": end - start,
        "completed_rows": len(completed & assigned),
        "missing_indices": missing,
        "failure_count": len(failures),
        "config_sha256": config.semantic_sha256,
        "base_identity_sha256": base_identity_sha256,
        "code_identity": code_identity,
        "code_compatibility": code_compatibility,
        "dataset": dataset_identity,
        "token_contract": token_contract,
        "generation": resume_identity["generation"],
        "status": "complete" if not missing and not failures else "failed",
    }
    write_json_atomic(shard_dir / "manifest.json", manifest)
    print(json.dumps(manifest, sort_keys=True), flush=True)
    if manifest["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
