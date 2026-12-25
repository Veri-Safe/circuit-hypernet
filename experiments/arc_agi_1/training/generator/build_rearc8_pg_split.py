#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import uuid
from collections import defaultdict
from pathlib import Path

import numpy as np
from datasets import load_from_disk
from nvarc_qwen3.rearc_scale_schedule import schedule_manifest
from nvarc_qwen3.rearc_subset_common import (
    SourceContract,
    SubsetSpec,
    dataset_semantic_sha256,
    dataset_stats,
    inspect_source,
    validate_rearc8_selection,
    selection_score,
    validate_derived,
)


FORMAT_VERSION = "nvarc_pg_rearc8_exclusion_split_v1"
ALGORITHM = "rearc8_pg_s24_excl_base_s42_v1"
SOURCE_CONTRACT = SourceContract(
    fingerprint="332b5af0e60bee1d",
    rows=102_392,
    puzzles=400,
)
SCHEDULE_SHA256 = (
    "2a98e42bb28f5be78e6c48d852d461d84b2ad4f3980100043ac3c2582f650868"
)
SPEC = SubsetSpec(
    algorithm_version=ALGORITHM,
    seed=24,
    rows_per_puzzle=8,
    output_split=ALGORITHM,
    expected_assistant_events=20_826,
)


def _npy_sha256(indices: np.ndarray) -> str:
    buffer = io.BytesIO()
    np.save(buffer, np.asarray(indices, dtype=np.int64), allow_pickle=False)
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def _select_indices(puzzle_names: list[str], base_indices: np.ndarray) -> np.ndarray:
    excluded = set(int(index) for index in base_indices.tolist())
    grouped: dict[str, list[int]] = defaultdict(list)
    for source_index, puzzle_name in enumerate(puzzle_names):
        if source_index not in excluded:
            grouped[puzzle_name].append(source_index)
    selected: list[int] = []
    for puzzle_name in sorted(grouped):
        candidates = grouped[puzzle_name]
        if len(candidates) < SPEC.rows_per_puzzle:
            raise ValueError(f"Puzzle {puzzle_name} has only {len(candidates)} candidates")
        ranked = sorted(
            candidates,
            key=lambda source_index: (
                selection_score(
                    spec=SPEC,
                    source_fingerprint=SOURCE_CONTRACT.fingerprint,
                    puzzle_name=puzzle_name,
                    source_index=source_index,
                ),
                source_index,
            ),
        )
        selected.extend(ranked[: SPEC.rows_per_puzzle])
    return np.asarray(sorted(selected), dtype=np.int64)


def build_split(
    *,
    source_path: Path,
    base_indices_path: Path,
    output_root: Path,
) -> dict[str, object]:
    destination = output_root.expanduser().resolve()
    manifest_path = destination / "manifest.json"
    dataset_path = destination / "hf" / "train"
    indices_path = destination / "indices" / f"{ALGORITHM}.npy"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"Existing split manifest has the wrong format: {manifest_path}")
        if manifest.get("base_indices_sha256") != _npy_sha256(np.load(base_indices_path, allow_pickle=False)):
            raise ValueError("Base indices changed")
        dataset = load_from_disk(dataset_path)
        if dataset_semantic_sha256(dataset) != manifest["output_row_semantic_sha256"]:
            raise ValueError("Existing PG split row contents changed")
        if _npy_sha256(np.load(indices_path, allow_pickle=False)) != manifest["indices_sha256"]:
            raise ValueError("Existing PG split indices changed")
        return manifest
    if destination.exists():
        raise FileExistsError(f"Refusing partial existing destination: {destination}")

    source = load_from_disk(source_path.expanduser().resolve())
    puzzle_names = inspect_source(source, SOURCE_CONTRACT)
    base_indices = np.load(base_indices_path.expanduser().resolve(), allow_pickle=False).astype(
        np.int64
    )
    validate_rearc8_selection(puzzle_names, base_indices, contract=SOURCE_CONTRACT)
    selected_indices = _select_indices(puzzle_names, base_indices)
    if set(base_indices.tolist()) & set(selected_indices.tolist()):
        raise ValueError("PG split overlaps the frozen base checkpoint's training rows")

    selected = source.select(selected_indices.tolist())
    stats = validate_derived(
        selected,
        source,
        source_contract=SOURCE_CONTRACT,
        spec=SPEC,
    )
    row_digest = dataset_semantic_sha256(selected)
    _, training_schedule = schedule_manifest(
        selected["puzzle_name"],
        rows_per_puzzle=8,
        seed=42,
        logical_epochs=50,
        global_batch_size=256,
    )
    if training_schedule["schedule_sha256"] != SCHEDULE_SHA256:
        raise ValueError("Derived PG training schedule changed")

    temporary = destination.parent / (
        f".{destination.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}"
    )
    temporary.mkdir(parents=True)
    try:
        (temporary / "hf").mkdir()
        (temporary / "indices").mkdir()
        selected.save_to_disk(temporary / "hf" / "train")
        np.save(
            temporary / "indices" / f"{ALGORITHM}.npy",
            selected_indices,
            allow_pickle=False,
        )
        reloaded = load_from_disk(temporary / "hf" / "train")
        if dataset_semantic_sha256(reloaded) != row_digest:
            raise ValueError("Saved PG split row contents changed during round-trip")
        if dataset_stats(reloaded) != stats:
            raise ValueError("Saved PG split statistics changed during round-trip")
        manifest: dict[str, object] = {
            "format_version": FORMAT_VERSION,
            "algorithm_version": ALGORITHM,
            "selection_seed": 24,
            "base_subset_seed": 42,
            "source_path": str(source_path.expanduser().resolve()),
            "source_fingerprint": SOURCE_CONTRACT.fingerprint,
            "source_rows": SOURCE_CONTRACT.rows,
            "source_puzzles": SOURCE_CONTRACT.puzzles,
            "base_indices_path": str(base_indices_path.expanduser().resolve()),
            "base_indices_sha256": _npy_sha256(base_indices),
            "indices_path": f"indices/{ALGORITHM}.npy",
            "indices_sha256": _npy_sha256(selected_indices),
            "base_pg_overlap_rows": 0,
            "output_dataset_path": "hf/train",
            "output_fingerprint": reloaded._fingerprint,
            "output_row_semantic_sha256": row_digest,
            "output_stats": stats,
            "training_schedule": training_schedule,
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


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build the non-overlapping seed-24 RE-ARC-8 PG split"
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--base-indices", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    manifest = build_split(
        source_path=args.source,
        base_indices_path=args.base_indices,
        output_root=args.output_root,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
