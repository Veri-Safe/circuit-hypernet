from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import sys
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from datasets import Dataset, load_from_disk
from transformers import AutoTokenizer


S3_ROOT = Path(__file__).resolve().parents[1]
HC_ROOT = S3_ROOT.parent
S1_SRC = HC_ROOT / "s1_lora_sft" / "src"
sys.path.insert(0, str(S1_SRC))

from nvarc_qwen3.arc_eval_protocol import (  # noqa: E402
    ARC_AGI1_CHALLENGE_SHA256,
    ARC_AGI1_PUBLIC_VALIDATION_CONFIG_SHA256,
    ARC_AGI1_PUBLIC_VALIDATION_PROTOCOL_VERSION,
    build_author_view_specs,
    canonical_view_spec,
    format_qwen_prompt,
    grid_to_string,
    load_challenges,
    load_frozen_config,
    transform_test_view,
    truncate_prompt_to_tokens,
    validate_arc_agi1_identity,
)
from nvarc_qwen3.rearc_subset_common import (  # noqa: E402
    SourceContract,
    SubsetSpec,
    inspect_source,
    validate_rearc8_selection,
    selection_score,
)


FORMAT_VERSION = "nvarc_rearc8_union_fast128_v1"
SOURCE_CONTRACT = SourceContract(
    fingerprint="332b5af0e60bee1d", rows=102_392, puzzles=400
)
PG_ALGORITHM = "rearc8_pg_s24_excl_base_s42_v1"
EXPECTED = {
    "base_rows": 3_200,
    "base_events": 20_743,
    "pg_rows": 3_200,
    "pg_events": 20_826,
    "public_rows": 7_123,
    "public_puzzles": 400,
    "rows": 13_523,
    "puzzles": 800,
    "events": 48_692,
    "trace_shards": 240,
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _indices_sha256(indices: np.ndarray) -> str:
    buffer = io.BytesIO()
    np.save(buffer, np.asarray(indices, dtype=np.int64), allow_pickle=False)
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def _assistant_events(messages: Sequence[Mapping[str, Any]]) -> int:
    return sum(
        str(message.get("role", "")).lower() == "assistant"
        for message in messages
    )


def _estimate_cumulative_cost(tokenizer: Any, messages: Sequence[Mapping[str, Any]]) -> int:
    cost = 0
    for message_index in range(0, len(messages), 2):
        prefix = messages[: message_index + 1]
        prompt = tokenizer.apply_chat_template(
            prefix,
            tokenize=False,
            add_generation_prompt=True,
            add_special_tokens=False,
        )
        cost += len(tokenizer.encode(prompt, add_special_tokens=False))
        cost += len(tokenizer.encode(str(messages[message_index + 1]["content"])))
    return max(cost, 1)


def _select_pg_indices(
    puzzle_names: Sequence[str], base_indices: np.ndarray
) -> np.ndarray:
    excluded = {int(value) for value in base_indices.tolist()}
    grouped: dict[str, list[int]] = defaultdict(list)
    for source_index, puzzle_name in enumerate(puzzle_names):
        if source_index not in excluded:
            grouped[str(puzzle_name)].append(source_index)
    spec = SubsetSpec(
        algorithm_version=PG_ALGORITHM,
        seed=24,
        rows_per_puzzle=8,
        output_split="rearc8_pg_s24_excl_base_s42_v1",
        expected_assistant_events=EXPECTED["pg_events"],
    )
    selected: list[int] = []
    for puzzle_name in sorted(grouped):
        candidates = grouped[puzzle_name]
        if len(candidates) < spec.rows_per_puzzle:
            raise ValueError(f"Puzzle {puzzle_name} has only {len(candidates)} candidates")
        ranked = sorted(
            candidates,
            key=lambda source_index: (
                selection_score(
                    spec=spec,
                    source_fingerprint=SOURCE_CONTRACT.fingerprint,
                    puzzle_name=puzzle_name,
                    source_index=source_index,
                ),
                source_index,
            ),
        )
        selected.extend(ranked[: spec.rows_per_puzzle])
    return np.asarray(sorted(selected), dtype=np.int64)


def _rearc_rows(
    source: Any,
    indices: np.ndarray,
    *,
    source_name: str,
    tokenizer: Any,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for source_index in indices.tolist():
        row = source[int(source_index)]
        messages = [
            {"role": str(message["role"]), "content": str(message["content"])}
            for message in row["messages"]
        ]
        rows.append(
            {
                "puzzle_name": str(row["puzzle_name"]),
                "messages": messages,
                "trace_generation_mode": "cumulative_generated",
                "source_name": source_name,
                "source_index": int(source_index),
                "view_index": -1,
                "test_index": -1,
                "estimated_trace_cost": _estimate_cumulative_cost(
                    tokenizer, messages
                ),
            }
        )
    return rows


def _public_rows(
    *,
    challenge_path: Path,
    protocol_path: Path,
    tokenizer: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    protocol, protocol_sha256 = load_frozen_config(
        protocol_path,
        ARC_AGI1_PUBLIC_VALIDATION_PROTOCOL_VERSION,
        ARC_AGI1_PUBLIC_VALIDATION_CONFIG_SHA256,
    )
    challenges = load_challenges(challenge_path)
    identity = validate_arc_agi1_identity(challenges)
    if identity["challenge_semantic_sha256"] != ARC_AGI1_CHALLENGE_SHA256:
        raise ValueError("ARC-AGI-1 challenge identity changed")
    prompt_config = protocol["prompt"]
    max_input_tokens = int(prompt_config["max_sequence_length"]) - int(
        prompt_config["max_new_tokens"]
    )
    view_config = protocol["selection_views"]

    rows: list[dict[str, Any]] = []
    source_index = 0
    removed_demo_counts: dict[str, int] = defaultdict(int)
    for task_id in sorted(challenges):
        task = challenges[task_id]
        specs = [canonical_view_spec(len(task["train"]))]
        specs.extend(
            build_author_view_specs(
                len(task["train"]),
                augment_n=int(view_config["author_augment_n"]),
                seed=int(view_config["seed"]),
            )
        )
        for test_index in range(len(task["test"])):
            for ordinal, spec in enumerate(specs):
                transformed = transform_test_view(task, test_index, spec)
                prompt, prompt_tokens, removed = truncate_prompt_to_tokens(
                    transformed,
                    lambda text: tokenizer.encode(text, add_special_tokens=False),
                    max_input_tokens,
                )
                retained_train = transformed["train"][removed:]
                messages: list[dict[str, str]] = []
                for example in retained_train:
                    messages.append(
                        {
                            "role": "user",
                            "content": grid_to_string(example["input"]),
                        }
                    )
                    messages.append(
                        {
                            "role": "assistant",
                            "content": grid_to_string(example["output"]),
                        }
                    )
                messages.append(
                    {
                        "role": "user",
                        "content": grid_to_string(transformed["test_input"]),
                    }
                )
                messages.append({"role": "assistant", "content": ""})
                rendered = tokenizer.apply_chat_template(
                    messages[:-1],
                    tokenize=False,
                    add_generation_prompt=True,
                    add_special_tokens=False,
                )
                if rendered != prompt or prompt != format_qwen_prompt(
                    retained_train, transformed["test_input"]
                ):
                    raise ValueError(
                        f"Public prompt parity failed for {task_id}:{test_index}:{ordinal}"
                    )
                removed_demo_counts[str(removed)] += 1
                rows.append(
                    {
                        "puzzle_name": f"arc1_public::{task_id}",
                        "messages": messages,
                        "trace_generation_mode": "final_only_gold_prefix",
                        "source_name": (
                            "arc1_public_canonical"
                            if ordinal == 0
                            else "arc1_public_author_view"
                        ),
                        "source_index": source_index,
                        "view_index": ordinal,
                        "test_index": test_index,
                        "estimated_trace_cost": max(prompt_tokens, 1),
                    }
                )
                source_index += 1
    metadata = {
        "challenge_path": str(challenge_path.resolve()),
        "challenge_file_sha256": _sha256_file(challenge_path),
        "challenge_semantic_sha256": identity["challenge_semantic_sha256"],
        "protocol_path": str(protocol_path.resolve()),
        "protocol_sha256": protocol_sha256,
        "solutions_loaded": False,
        "removed_demo_counts": dict(sorted(removed_demo_counts.items())),
    }
    return rows, metadata


def _stable_row_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        str(row["source_name"]),
        str(row["puzzle_name"]),
        int(row["source_index"]),
        int(row["view_index"]),
        int(row["test_index"]),
    )


def _balance_rows(rows: list[dict[str, Any]], num_shards: int) -> list[dict[str, Any]]:
    capacities = [
        len(rows) * (shard + 1) // num_shards
        - len(rows) * shard // num_shards
        for shard in range(num_shards)
    ]
    buckets: list[list[dict[str, Any]]] = [[] for _ in range(num_shards)]
    costs = [0] * num_shards
    ordered = sorted(
        rows,
        key=lambda row: (-int(row["estimated_trace_cost"]), _stable_row_key(row)),
    )
    for row in ordered:
        candidates = [
            shard
            for shard, capacity in enumerate(capacities)
            if len(buckets[shard]) < capacity
        ]
        shard = min(candidates, key=lambda value: (costs[value], value))
        assigned = dict(row)
        assigned["trace_shard_id"] = shard
        buckets[shard].append(assigned)
        costs[shard] += int(row["estimated_trace_cost"])
    flattened: list[dict[str, Any]] = []
    for shard, bucket in enumerate(buckets):
        if len(bucket) != capacities[shard]:
            raise AssertionError(f"Shard {shard} capacity was not filled")
        flattened.extend(sorted(bucket, key=_stable_row_key))
    return flattened


def _manifest_stats(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    source_rows: dict[str, int] = defaultdict(int)
    mode_rows: dict[str, int] = defaultdict(int)
    shard_costs: dict[int, int] = defaultdict(int)
    shard_rows: dict[int, int] = defaultdict(int)
    for row in rows:
        source_rows[str(row["source_name"])] += 1
        mode = str(row["trace_generation_mode"])
        mode_rows[mode] += 1
        shard = int(row["trace_shard_id"])
        shard_rows[shard] += 1
        shard_costs[shard] += int(row["estimated_trace_cost"])
    return {
        "rows": len(rows),
        "puzzles": len({str(row["puzzle_name"]) for row in rows}),
        "events": sum(
            _assistant_events(row["messages"])
            if row["trace_generation_mode"] == "cumulative_generated"
            else 1
            for row in rows
        ),
        "source_rows": dict(sorted(source_rows.items())),
        "generation_mode_rows": dict(sorted(mode_rows.items())),
        "trace_shards": len(shard_rows),
        "shard_row_min": min(shard_rows.values()),
        "shard_row_max": max(shard_rows.values()),
        "estimated_shard_cost_min": min(shard_costs.values()),
        "estimated_shard_cost_max": max(shard_costs.values()),
    }


def build(args: argparse.Namespace) -> dict[str, Any]:
    destination = args.output_root.resolve()
    manifest_path = destination / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"Existing union manifest has wrong format: {manifest_path}")
        dataset = load_from_disk(destination / "hf" / "train")
        stats = _manifest_stats(dataset)
        if stats != manifest["stats"]:
            raise ValueError("Existing union dataset no longer matches its manifest")
        return manifest
    if destination.exists():
        raise FileExistsError(f"Refusing partial existing destination: {destination}")

    source = load_from_disk(args.rearc_source)
    puzzle_names = inspect_source(source, SOURCE_CONTRACT)
    base_indices = np.load(args.base_indices, allow_pickle=False).astype(np.int64)
    validate_rearc8_selection(puzzle_names, base_indices, contract=SOURCE_CONTRACT)
    pg_indices = _select_pg_indices(puzzle_names, base_indices)
    if set(base_indices.tolist()) & set(pg_indices.tolist()):
        raise ValueError("Seed42 and seed24 exclusion-set indices overlap")

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer, local_files_only=True, trust_remote_code=False
    )
    rows = _rearc_rows(
        source, base_indices, source_name="rearc8_s42", tokenizer=tokenizer
    )
    rows.extend(
        _rearc_rows(
            source,
            pg_indices,
            source_name="rearc8_pg_s24_excl_base_s42_v1",
            tokenizer=tokenizer,
        )
    )
    public_rows, public_metadata = _public_rows(
        challenge_path=args.arc1_challenges,
        protocol_path=args.arc1_protocol,
        tokenizer=tokenizer,
    )
    rows.extend(public_rows)
    balanced = _balance_rows(rows, EXPECTED["trace_shards"])
    stats = _manifest_stats(balanced)
    expected_stats = {
        "rows": EXPECTED["rows"],
        "puzzles": EXPECTED["puzzles"],
        "events": EXPECTED["events"],
        "trace_shards": EXPECTED["trace_shards"],
    }
    observed = {key: stats[key] for key in expected_stats}
    if observed != expected_stats:
        raise ValueError(f"Union contract mismatch: {observed} != {expected_stats}")
    if sum(_assistant_events(row["messages"]) for row in balanced if row["source_name"] == "rearc8_s42") != EXPECTED["base_events"]:
        raise ValueError("Seed42 RE-ARC-8 event count changed")
    if sum(_assistant_events(row["messages"]) for row in balanced if row["source_name"] == "rearc8_pg_s24_excl_base_s42_v1") != EXPECTED["pg_events"]:
        raise ValueError("Seed24 exclusion-set event count changed")
    if len(public_rows) != EXPECTED["public_rows"]:
        raise ValueError("ARC public row count changed")

    temporary = destination.parent / f".{destination.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}"
    temporary.mkdir(parents=True)
    try:
        (temporary / "hf").mkdir()
        (temporary / "indices").mkdir()
        np.save(temporary / "indices" / "rearc8_s42.npy", base_indices, allow_pickle=False)
        np.save(
            temporary / "indices" / "rearc8_pg_s24_excl_base_s42_v1.npy",
            pg_indices,
            allow_pickle=False,
        )
        dataset = Dataset.from_list(balanced)
        dataset.save_to_disk(temporary / "hf" / "train")
        reloaded = load_from_disk(temporary / "hf" / "train")
        reloaded_stats = _manifest_stats(reloaded)
        if reloaded_stats != stats:
            raise ValueError("Saved union dataset changed during Arrow round-trip")
        manifest = {
            "format_version": FORMAT_VERSION,
            "source_rearc_path": str(args.rearc_source.resolve()),
            "source_rearc_fingerprint": SOURCE_CONTRACT.fingerprint,
            "base_indices_sha256": _indices_sha256(base_indices),
            "pg_algorithm": PG_ALGORITHM,
            "pg_indices_sha256": _indices_sha256(pg_indices),
            "base_pg_overlap_rows": 0,
            "arc1_public": public_metadata,
            "cost_balancing": {
                "algorithm": "capacity_constrained_lpt_v1",
                "num_trace_shards": EXPECTED["trace_shards"],
                "dataset_order_is_shard_assignment": True,
            },
            "stats": stats,
            "dataset_fingerprint": getattr(reloaded, "_fingerprint", None),
        }
        (temporary / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary.replace(destination)
        return manifest
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rearc_source",
        type=Path,
        default=HC_ROOT / "datasets/nvarc/augmented/grids_v15/rearc",
    )
    parser.add_argument(
        "--base_indices",
        type=Path,
        default=HC_ROOT / "datasets/nvarc/derived/rearc_scale_s42/indices/rearc8.npy",
    )
    parser.add_argument(
        "--arc1_challenges",
        type=Path,
        default=HC_ROOT
        / "datasets/arc_agi_1/evaluation/arc-agi_evaluation_challenges.json",
    )
    parser.add_argument(
        "--arc1_protocol",
        type=Path,
        default=HC_ROOT
        / "s1_lora_sft/configs/nvarc_qwen3/eval_arc_agi1_public_validation_v1.json",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=HC_ROOT / "base_models/qwen/Qwen3-4B-Thinking-2507-16t",
    )
    parser.add_argument(
        "--output_root",
        type=Path,
        default=HC_ROOT / "datasets/nvarc/derived/rearc8_union_fast128_v1",
    )
    return parser.parse_args()


def main() -> None:
    manifest = build(parse_args())
    print(json.dumps(manifest, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
