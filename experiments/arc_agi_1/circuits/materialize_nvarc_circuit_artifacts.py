from __future__ import annotations

# ruff: noqa: E402

import argparse
import json
import os
import re
import sys
import time
import traceback
from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path


S3_ROOT = Path(__file__).resolve().parents[1]
HC_ROOT = S3_ROOT.parent
os.environ.setdefault("HC_ROOT", str(HC_ROOT))
sys.path.insert(0, str(S3_ROOT / "src"))

from s3circuit.nvarc_circuit.config import load_config
from s3circuit.nvarc_circuit.finalize import (
    materialize_final_shard,
    validate_final_shard,
)
from s3circuit.nvarc_circuit.identity import sha256_file
from s3circuit.nvarc_circuit.generation import normalize_replay_validation_modes
from s3circuit.nvarc_circuit.payload import (
    PAYLOAD_FORMAT,
    CompactPayload,
    read_payload_chunk,
)
from s3circuit.nvarc_circuit.policy import load_production_policy
from s3circuit.nvarc_circuit.storage import load_safetensors_bundle, write_json_atomic
from s3circuit.nvarc_circuit.wiring_audit_policy import (
    load_wiring_audit_policy,
)


PRODUCTION_PAYLOAD_MANIFEST_FORMAT = "nvarc_rearc_payload_work_unit_v1"
PRODUCTION_FINAL_MANIFEST_FORMAT = "nvarc_rearc_circuit_final_work_unit_v1"
WIRING_AUDIT_PAYLOAD_MANIFEST_FORMAT = (
    "nvarc_rearc_wiring_audit_payload_work_unit_v1"
)
WIRING_AUDIT_FINAL_MANIFEST_FORMAT = (
    "nvarc_rearc_wiring_audit_final_work_unit_v1"
)
WIRING_AUDIT_ELIGIBILITY = "diagnostic_only"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert one committed payload work unit into final 59D/trail shards."
    )
    parser.add_argument("--config", type=Path, required=True)
    policy_group = parser.add_mutually_exclusive_group(required=True)
    policy_group.add_argument("--policy", type=Path)
    policy_group.add_argument("--wiring_audit_policy", type=Path)
    parser.add_argument("--payload_work_unit", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--delete_source_payload",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--max_runtime_seconds",
        type=float,
        default=0.0,
        help=(
            "Pause with exit code 75 at a committed final-shard boundary after "
            "this runtime. Zero disables the deadline."
        ),
    )
    parser.add_argument(
        "--events_per_shard",
        type=int,
        default=0,
        help=(
            "Override the configured final shard size. One enables event-level "
            "atomic resume; zero preserves the configured behavior."
        ),
    )
    parser.add_argument(
        "--event_workers",
        type=int,
        default=1,
        help=(
            "Materialize this many one-event shards concurrently inside a work "
            "unit. Values above one require events_per_shard=1 and use fork on "
            "Linux so loaded compact payloads remain copy-on-write shared."
        ),
    )
    parser.add_argument(
        "--skip_trails",
        action="store_true",
        help=(
            "Materialize exact 59D vectors and target diagnostics without "
            "computing top-k attribution trails. Existing trail shards remain "
            "valid and resumable in the same work unit."
        ),
    )
    return parser.parse_args()


def _remove_bundle(path: Path) -> None:
    for item in (path, path.with_suffix(".json"), Path(str(path) + ".done")):
        item.unlink(missing_ok=True)


def _mark_payload_deletion_started(path: Path, manifest: dict) -> None:
    manifest["payload_deletion_status"] = "deleting"
    write_json_atomic(path, manifest)


def _mark_payload_deletion_complete(path: Path, manifest: dict) -> None:
    manifest["payload_deleted"] = True
    manifest["payload_deletion_status"] = "complete"
    write_json_atomic(path, manifest)


def _validate_published_work_unit(
    manifest: dict,
    *,
    output: Path,
    config_sha256: str,
    policy_sha256: str,
    manifest_format: str,
    policy_eligibility: str | None,
) -> None:
    expected = {
        "format": manifest_format,
        "status": "complete",
        "config_sha256": config_sha256,
        "production_policy_sha256": policy_sha256,
    }
    if policy_eligibility is not None:
        expected["policy_eligibility"] = policy_eligibility
    mismatches = {
        key: {"expected": value, "actual": manifest.get(key)}
        for key, value in expected.items()
        if manifest.get(key) != value
    }
    if mismatches:
        raise ValueError(f"Published final work-unit identity changed: {mismatches}")
    events = 0
    seen: set[str] = set()
    for shard in manifest.get("shards", []):
        path = output / shard["path"]
        if sha256_file(path) != shard["tensor_sha256"]:
            raise ValueError(f"Published final shard checksum changed: {path}")
        validation = validate_final_shard(
            path,
            expected_config_sha256=config_sha256,
            expected_policy_sha256=policy_sha256,
        )
        if policy_eligibility is not None and validation["metadata"].get(
            "policy_eligibility"
        ) != policy_eligibility:
            raise ValueError(f"Published final shard eligibility changed: {path}")
        if validation["events"] != int(shard["events"]):
            raise ValueError(f"Published final shard event count changed: {path}")
        overlap = seen.intersection(validation["event_keys"])
        if overlap:
            raise ValueError(
                f"Published final work unit repeats events: {sorted(overlap)[:5]}"
            )
        seen.update(validation["event_keys"])
        events += int(validation["events"])
    if events != int(manifest.get("events", -1)) or len(seen) != events:
        raise ValueError("Published final work-unit coverage changed")


_FINAL_PART_PATTERN = re.compile(r"part_(\d{5})\.safetensors")


def _load_partial_final_shards(
    output: Path,
    *,
    config_sha256: str,
    policy_sha256: str,
    policy_eligibility: str | None,
) -> tuple[list[dict], dict[str, dict[str, str]], dict[str, str], int]:
    """Validate and inventory shards committed before the work-unit manifest."""
    shards = []
    source_by_event: dict[str, dict[str, str]] = {}
    artifact_by_event: dict[str, str] = {}
    next_index = 0
    for path in sorted(output.glob("part_*.safetensors")):
        match = _FINAL_PART_PATTERN.fullmatch(path.name)
        if match is None:
            raise ValueError(f"Unexpected partial final shard name: {path}")
        part_index = int(match.group(1))
        next_index = max(next_index, part_index + 1)
        validation = validate_final_shard(
            path,
            expected_config_sha256=config_sha256,
            expected_policy_sha256=policy_sha256,
        )
        metadata = validation["metadata"]
        if policy_eligibility is not None and metadata.get(
            "policy_eligibility"
        ) != policy_eligibility:
            raise ValueError(f"Partial final shard eligibility changed: {path}")
        source_hashes = metadata.get("source_payload_sha256")
        if not isinstance(source_hashes, dict) or not source_hashes or any(
            not isinstance(key, str) or not isinstance(value, str)
            for key, value in source_hashes.items()
        ):
            raise ValueError(f"Partial final shard has invalid source identity: {path}")
        event_keys = tuple(validation["event_keys"])
        overlap = set(event_keys).intersection(source_by_event)
        if overlap:
            raise ValueError(
                f"Partial final shards repeat events: {sorted(overlap)[:5]}"
            )
        normalized_hashes = {
            str(key): str(value) for key, value in source_hashes.items()
        }
        for event_key in event_keys:
            source_by_event[event_key] = normalized_hashes
        for event_key, artifact_id in zip(
            event_keys, validation["artifact_ids"], strict=True
        ):
            artifact_by_event[event_key] = artifact_id
        shards.append(
            {
                "path": path.name,
                "events": int(validation["events"]),
                "first_event_key": event_keys[0],
                "last_event_key": event_keys[-1],
                "tensor_sha256": sha256_file(path),
                "trail_materialization": validation["trail_materialization"],
            }
        )
    return shards, source_by_event, artifact_by_event, next_index


def _final_shard_record(
    path: Path,
    *,
    payloads: Sequence[CompactPayload],
    config_sha256: str,
    policy_sha256: str,
    expected_source: dict[str, str],
    policy_eligibility: str | None,
) -> dict:
    validation = validate_final_shard(
        path,
        expected_config_sha256=config_sha256,
        expected_policy_sha256=policy_sha256,
    )
    expected_event_keys = tuple(payload.event_key for payload in payloads)
    expected_artifact_ids = tuple(payload.artifact_id for payload in payloads)
    if (
        validation["event_keys"] != expected_event_keys
        or validation["artifact_ids"] != expected_artifact_ids
        or validation["events"] != len(payloads)
    ):
        raise ValueError(f"Final shard event or artifact identity changed: {path}")
    metadata = validation["metadata"]
    if metadata.get("source_payload_sha256") != expected_source:
        raise ValueError(f"Final shard source identity changed: {path}")
    if policy_eligibility is not None and metadata.get(
        "policy_eligibility"
    ) != policy_eligibility:
        raise ValueError(f"Final shard eligibility changed: {path}")
    return {
        "path": path.name,
        "events": len(payloads),
        "first_event_key": expected_event_keys[0],
        "last_event_key": expected_event_keys[-1],
        "tensor_sha256": sha256_file(path),
        "trail_materialization": validation["trail_materialization"],
    }


def _event_shard_record(
    path: Path,
    *,
    payload: CompactPayload,
    config_sha256: str,
    policy_sha256: str,
    expected_source: dict[str, str],
    policy_eligibility: str | None,
) -> dict:
    return _final_shard_record(
        path,
        payloads=(payload,),
        config_sha256=config_sha256,
        policy_sha256=policy_sha256,
        expected_source=expected_source,
        policy_eligibility=policy_eligibility,
    )


def _bundle_parts(path: Path) -> tuple[Path, Path, Path]:
    return path, path.with_suffix(".json"), Path(str(path) + ".done")


def _existing_final_shard_record(
    path: Path,
    *,
    payloads: Sequence[CompactPayload],
    config_sha256: str,
    policy_sha256: str,
    expected_source: dict[str, str],
    policy_eligibility: str | None,
) -> dict | None:
    present = [item for item in _bundle_parts(path) if item.exists()]
    if not present:
        return None
    if len(present) != 3:
        raise ValueError(f"Existing final shard bundle is incomplete: {path}")
    return _final_shard_record(
        path,
        payloads=payloads,
        config_sha256=config_sha256,
        policy_sha256=policy_sha256,
        expected_source=expected_source,
        policy_eligibility=policy_eligibility,
    )


def _existing_event_shard_record(
    path: Path,
    *,
    payload: CompactPayload,
    config_sha256: str,
    policy_sha256: str,
    expected_source: dict[str, str],
    policy_eligibility: str | None,
) -> dict | None:
    return _existing_final_shard_record(
        path,
        payloads=(payload,),
        config_sha256=config_sha256,
        policy_sha256=policy_sha256,
        expected_source=expected_source,
        policy_eligibility=policy_eligibility,
    )


def _write_one_event_shard(
    path: Path,
    *,
    payload: CompactPayload,
    config_sha256: str,
    policy_sha256: str,
    expected_source: dict[str, str],
    max_trails: int,
    epsilon: float,
    policy_eligibility: str | None,
    include_trails: bool,
) -> None:
    materialize_final_shard(
        path,
        [payload],
        config_sha256=config_sha256,
        production_policy_sha256=policy_sha256,
        source_payload_sha256=expected_source,
        max_trails=max_trails,
        epsilon=epsilon,
        policy_eligibility=policy_eligibility,
        include_trails=include_trails,
    )


def _write_or_reuse_event_shard(
    path: Path,
    *,
    payload: CompactPayload,
    config_sha256: str,
    policy_sha256: str,
    expected_source: dict[str, str],
    max_trails: int,
    epsilon: float,
    policy_eligibility: str | None,
    include_trails: bool,
) -> None:
    existing = _existing_event_shard_record(
        path,
        payload=payload,
        config_sha256=config_sha256,
        policy_sha256=policy_sha256,
        expected_source=expected_source,
        policy_eligibility=policy_eligibility,
    )
    if existing is not None:
        return
    try:
        _write_one_event_shard(
            path,
            payload=payload,
            config_sha256=config_sha256,
            policy_sha256=policy_sha256,
            expected_source=expected_source,
            max_trails=max_trails,
            epsilon=epsilon,
            policy_eligibility=policy_eligibility,
            include_trails=include_trails,
        )
    except FileExistsError as error:
        try:
            existing = _existing_event_shard_record(
                path,
                payload=payload,
                config_sha256=config_sha256,
                policy_sha256=policy_sha256,
                expected_source=expected_source,
                policy_eligibility=policy_eligibility,
            )
        except Exception as validation_error:
            raise validation_error from error
        if existing is None:
            raise


@contextmanager
def _output_materialization_lock(output: Path):
    import fcntl

    lock_path = (output / ".materialize.lock").resolve()
    held_locks = getattr(_output_materialization_lock, "_held_locks", set())
    if lock_path in held_locks:
        yield
        return
    held_locks.add(lock_path)
    _output_materialization_lock._held_locks = held_locks
    try:
        with lock_path.open("a", encoding="utf-8") as lock_handle:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
    finally:
        held_locks.remove(lock_path)


def _materialize_event_batch(
    assignments: list[tuple[Path, CompactPayload]],
    *,
    event_workers: int,
    config_sha256: str,
    policy_sha256: str,
    expected_source: dict[str, str],
    max_trails: int,
    epsilon: float,
    policy_eligibility: str | None,
    include_trails: bool,
) -> list[dict]:
    if not assignments:
        return []
    output = assignments[0][0].parent
    if any(path.parent != output for path, _payload in assignments):
        raise ValueError("Event materialization assignments cross output roots")
    with _output_materialization_lock(output):
        return _materialize_event_batch_unlocked(
            assignments,
            event_workers=event_workers,
            config_sha256=config_sha256,
            policy_sha256=policy_sha256,
            expected_source=expected_source,
            max_trails=max_trails,
            epsilon=epsilon,
            policy_eligibility=policy_eligibility,
            include_trails=include_trails,
        )


def _materialize_event_batch_unlocked(
    assignments: list[tuple[Path, CompactPayload]],
    *,
    event_workers: int,
    config_sha256: str,
    policy_sha256: str,
    expected_source: dict[str, str],
    max_trails: int,
    epsilon: float,
    policy_eligibility: str | None,
    include_trails: bool,
) -> list[dict]:
    pending = []
    for path, payload in assignments:
        if (
            _existing_event_shard_record(
                path,
                payload=payload,
                config_sha256=config_sha256,
                policy_sha256=policy_sha256,
                expected_source=expected_source,
                policy_eligibility=policy_eligibility,
            )
            is None
        ):
            pending.append((path, payload))

    use_fork = event_workers > 1 and hasattr(os, "fork")
    if use_fork:
        children: dict[int, Path] = {}
        for path, payload in pending:
            pid = os.fork()
            if pid == 0:
                try:
                    _write_or_reuse_event_shard(
                        path,
                        payload=payload,
                        config_sha256=config_sha256,
                        policy_sha256=policy_sha256,
                        expected_source=expected_source,
                        max_trails=max_trails,
                        epsilon=epsilon,
                        policy_eligibility=policy_eligibility,
                        include_trails=include_trails,
                    )
                except BaseException:  # noqa: BLE001
                    traceback.print_exc()
                    sys.stdout.flush()
                    sys.stderr.flush()
                    os._exit(1)
                os._exit(0)
            children[pid] = path

        failures = []
        for pid, path in children.items():
            _waited_pid, status = os.waitpid(pid, 0)
            if not os.WIFEXITED(status) or os.WEXITSTATUS(status) != 0:
                failures.append(
                    {
                        "path": str(path),
                        "wait_status": status,
                        "exit_code": (
                            os.WEXITSTATUS(status) if os.WIFEXITED(status) else None
                        ),
                        "signal": (
                            os.WTERMSIG(status) if os.WIFSIGNALED(status) else None
                        ),
                    }
                )
        if failures:
            raise RuntimeError(f"Parallel event materialization failed: {failures}")
    else:
        for path, payload in pending:
            _write_or_reuse_event_shard(
                path,
                payload=payload,
                config_sha256=config_sha256,
                policy_sha256=policy_sha256,
                expected_source=expected_source,
                max_trails=max_trails,
                epsilon=epsilon,
                policy_eligibility=policy_eligibility,
                include_trails=include_trails,
            )

    return [
        _event_shard_record(
            path,
            payload=payload,
            config_sha256=config_sha256,
            policy_sha256=policy_sha256,
            expected_source=expected_source,
            policy_eligibility=policy_eligibility,
        )
        for path, payload in assignments
    ]


def _main_unlocked(args: argparse.Namespace) -> int:
    started = time.monotonic()
    config = load_config(args.config)
    if args.events_per_shard < 0:
        raise ValueError("events_per_shard cannot be negative")
    if args.event_workers <= 0:
        raise ValueError("event_workers must be positive")
    events_per_shard = (
        args.events_per_shard
        if args.events_per_shard > 0
        else config.artifacts.final_events_per_shard
    )
    if args.event_workers > 1 and events_per_shard != 1:
        raise ValueError("Parallel event workers require events_per_shard=1")
    if args.wiring_audit_policy is not None:
        policy = load_wiring_audit_policy(
            args.wiring_audit_policy,
            config=config,
        )
        policy_eligibility = WIRING_AUDIT_ELIGIBILITY
        payload_manifest_format = WIRING_AUDIT_PAYLOAD_MANIFEST_FORMAT
        final_manifest_format = WIRING_AUDIT_FINAL_MANIFEST_FORMAT
        if args.delete_source_payload:
            raise ValueError("Diagnostic wiring payload deletion is forbidden")
    else:
        policy = load_production_policy(args.policy, config=config)
        policy_eligibility = None
        payload_manifest_format = PRODUCTION_PAYLOAD_MANIFEST_FORMAT
        final_manifest_format = PRODUCTION_FINAL_MANIFEST_FORMAT
    payload_root = args.payload_work_unit.resolve()
    payload_manifest_path = payload_root / "manifest.json"
    payload_manifest = json.loads(payload_manifest_path.read_text(encoding="utf-8"))
    expected = {
        "format": payload_manifest_format,
        "status": "complete",
        "config_sha256": config.semantic_sha256,
        "production_policy_sha256": policy.semantic_sha256,
    }
    if policy_eligibility is not None:
        expected["policy_eligibility"] = policy_eligibility
    mismatches = {
        key: {"expected": value, "actual": payload_manifest.get(key)}
        for key, value in expected.items()
        if payload_manifest.get(key) != value
    }
    if mismatches:
        raise ValueError(f"Payload work-unit identity changed: {mismatches}")
    work_unit = int(payload_manifest["work_unit"])
    output = (
        args.output.resolve()
        if args.output
        else Path(config.artifacts.output_root).resolve()
        / "final"
        / f"work_unit_{work_unit:04d}"
    )
    output.mkdir(parents=True, exist_ok=True)
    final_manifest_path = output / "manifest.json"
    if final_manifest_path.exists():
        existing = json.loads(final_manifest_path.read_text(encoding="utf-8"))
        if existing.get("status") == "complete":
            _validate_published_work_unit(
                existing,
                output=output,
                config_sha256=config.semantic_sha256,
                policy_sha256=policy.semantic_sha256,
                manifest_format=final_manifest_format,
                policy_eligibility=policy_eligibility,
            )
            if args.delete_source_payload and not existing.get(
                "payload_deleted", False
            ):
                if existing.get("payload_deletion_status") != "deleting":
                    for chunk in payload_manifest["chunks"]:
                        path = payload_root / chunk["path"]
                        if sha256_file(path) != chunk["tensor_sha256"]:
                            raise ValueError(
                                f"Source payload checksum changed before deletion: {path}"
                            )
                        _tensors, metadata = load_safetensors_bundle(
                            path,
                            expected_format=PAYLOAD_FORMAT,
                        )
                        expected_payload = {
                            "config_sha256": config.semantic_sha256,
                            "production_policy_sha256": policy.semantic_sha256,
                            "root_view": "joint_signed_raw_sum",
                        }
                        if policy_eligibility is not None:
                            expected_payload["policy_eligibility"] = (
                                policy_eligibility
                            )
                        if any(
                            metadata.get(key) != value
                            for key, value in expected_payload.items()
                        ):
                            raise ValueError(
                                "Source payload identity changed before deletion: "
                                f"{path}"
                            )
                    _mark_payload_deletion_started(final_manifest_path, existing)
                for chunk in payload_manifest["chunks"]:
                    _remove_bundle(payload_root / chunk["path"])
                _mark_payload_deletion_complete(final_manifest_path, existing)
            write_json_atomic(
                output / "progress.json",
                {
                    "phase": "cpu_materialization",
                    "status": "complete",
                    "work_unit": work_unit,
                    "events_complete": int(existing["events"]),
                    "events_total": int(existing["events"]),
                    "payload_deleted": bool(existing["payload_deleted"]),
                },
            )
            print(json.dumps(existing, indent=2, sort_keys=True))
            return 0
        raise ValueError("Existing final work-unit manifest is not complete")
    (
        shards,
        finalized_source_by_event,
        finalized_artifact_by_event,
        shard_index,
    ) = _load_partial_final_shards(
        output,
        config_sha256=config.semantic_sha256,
        policy_sha256=policy.semantic_sha256,
        policy_eligibility=policy_eligibility,
    )
    source_hashes = {}
    source_paths = []
    payload_event_keys: set[str] = set()
    completed = len(finalized_source_by_event)
    for chunk in payload_manifest["chunks"]:
        source_path = payload_root / chunk["path"]
        actual_sha = sha256_file(source_path)
        if actual_sha != chunk["tensor_sha256"]:
            raise ValueError(f"Source payload checksum changed: {source_path}")
        source_hashes[source_path.name] = actual_sha
        source_paths.append(source_path)
        expected_payload_identity = {
            "config_sha256": config.semantic_sha256,
            "production_policy_sha256": policy.semantic_sha256,
            "root_view": "joint_signed_raw_sum",
        }
        if policy_eligibility is not None:
            expected_payload_identity["policy_eligibility"] = policy_eligibility
        payloads = read_payload_chunk(
            source_path,
            expected_identity=expected_payload_identity,
        )
        event_keys = {payload.event_key for payload in payloads}
        if len(event_keys) != len(payloads) or payload_event_keys.intersection(
            event_keys
        ):
            raise ValueError("Payload work unit repeats an event key")
        payload_event_keys.update(event_keys)
        expected_source = {source_path.name: actual_sha}
        for event_key in event_keys.intersection(finalized_source_by_event):
            if finalized_source_by_event[event_key] != expected_source:
                raise ValueError(
                    "Partial final shard source identity changed for event "
                    f"{event_key}"
                )
        for payload in payloads:
            if payload.event_key in finalized_artifact_by_event and (
                finalized_artifact_by_event[payload.event_key] != payload.artifact_id
            ):
                raise ValueError(
                    "Partial final shard artifact identity changed for event "
                    f"{payload.event_key}"
                )
        pending_payloads = [
            payload
            for payload in payloads
            if payload.event_key not in finalized_source_by_event
        ]
        batch_size = args.event_workers if args.event_workers > 1 else events_per_shard
        for start in range(0, len(pending_payloads), batch_size):
            if (
                args.max_runtime_seconds > 0
                and time.monotonic() - started >= args.max_runtime_seconds
            ):
                progress = {
                    "phase": "cpu_materialization",
                    "status": "paused_deadline",
                    "work_unit": work_unit,
                    "events_complete": completed,
                    "events_total": int(payload_manifest["expected_events"]),
                }
                write_json_atomic(output / "progress.json", progress)
                print(json.dumps(progress, sort_keys=True), flush=True)
                return 75
            group = pending_payloads[start : start + batch_size]
            if args.event_workers > 1:
                assignments = [
                    (
                        output / f"part_{shard_index + offset:05d}.safetensors",
                        payload,
                    )
                    for offset, payload in enumerate(group)
                ]
                shards.extend(
                    _materialize_event_batch(
                        assignments,
                        event_workers=args.event_workers,
                        config_sha256=config.semantic_sha256,
                        policy_sha256=policy.semantic_sha256,
                        expected_source=expected_source,
                        max_trails=config.artifacts.max_trails,
                        epsilon=policy.path_epsilon,
                        policy_eligibility=policy_eligibility,
                        include_trails=not args.skip_trails,
                    )
                )
            else:
                path = output / f"part_{shard_index:05d}.safetensors"
                with _output_materialization_lock(output):
                    existing = _existing_final_shard_record(
                        path,
                        payloads=group,
                        config_sha256=config.semantic_sha256,
                        policy_sha256=policy.semantic_sha256,
                        expected_source=expected_source,
                        policy_eligibility=policy_eligibility,
                    )
                    if existing is None:
                        try:
                            materialize_final_shard(
                                path,
                                payloads=group,
                                config_sha256=config.semantic_sha256,
                                production_policy_sha256=policy.semantic_sha256,
                                source_payload_sha256=expected_source,
                                max_trails=config.artifacts.max_trails,
                                epsilon=policy.path_epsilon,
                                policy_eligibility=policy_eligibility,
                                include_trails=not args.skip_trails,
                            )
                        except FileExistsError as error:
                            try:
                                existing = _final_shard_record(
                                    path,
                                    payloads=group,
                                    config_sha256=config.semantic_sha256,
                                    policy_sha256=policy.semantic_sha256,
                                    expected_source=expected_source,
                                    policy_eligibility=policy_eligibility,
                                )
                            except Exception as validation_error:
                                raise validation_error from error
                        if existing is None:
                            existing = _final_shard_record(
                                path,
                                payloads=group,
                                config_sha256=config.semantic_sha256,
                                policy_sha256=policy.semantic_sha256,
                                expected_source=expected_source,
                                policy_eligibility=policy_eligibility,
                            )
                    shards.append(existing)
            completed += len(group)
            shard_index += len(group) if args.event_workers > 1 else 1
            for payload in group:
                finalized_source_by_event[payload.event_key] = expected_source
            progress = {
                "phase": "cpu_materialization",
                "work_unit": work_unit,
                "events_complete": completed,
                "events_total": int(payload_manifest["expected_events"]),
            }
            write_json_atomic(output / "progress.json", progress)
            print(json.dumps(progress, sort_keys=True), flush=True)
        del payloads
    if completed != int(payload_manifest["expected_events"]):
        raise ValueError("Payload work unit does not cover every expected event")
    if set(finalized_source_by_event) != payload_event_keys:
        raise ValueError("Final shards do not exactly cover the payload events")
    shards.sort(key=lambda item: item["path"])
    trail_modes = sorted(
        {str(item.get("trail_materialization", "computed")) for item in shards}
    )
    manifest = {
        "format": final_manifest_format,
        "status": "complete",
        "config_sha256": config.semantic_sha256,
        "production_policy_sha256": policy.semantic_sha256,
        "work_unit": work_unit,
        "events": completed,
        "unique_event_keys": len(finalized_source_by_event),
        "source_payload_sha256": source_hashes,
        "replay_validation_modes": list(
            normalize_replay_validation_modes(
                payload_manifest.get("replay_validation_modes")
            )
        ),
        "payload_deleted": False,
        "payload_deletion_status": "not_started",
        "trail_materialization": (
            trail_modes[0] if len(trail_modes) == 1 else "mixed"
        ),
        "shards": shards,
    }
    if policy_eligibility is not None:
        manifest["policy_eligibility"] = policy_eligibility
    write_json_atomic(final_manifest_path, manifest)
    _validate_published_work_unit(
        manifest,
        output=output,
        config_sha256=config.semantic_sha256,
        policy_sha256=policy.semantic_sha256,
        manifest_format=final_manifest_format,
        policy_eligibility=policy_eligibility,
    )
    if args.delete_source_payload:
        _mark_payload_deletion_started(final_manifest_path, manifest)
        for path in source_paths:
            _remove_bundle(path)
        _mark_payload_deletion_complete(final_manifest_path, manifest)
    write_json_atomic(
        output / "progress.json",
        {
            "phase": "cpu_materialization",
            "status": "complete",
            "work_unit": work_unit,
            "events_complete": completed,
            "events_total": completed,
            "payload_deleted": manifest["payload_deleted"],
        },
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    payload_root = args.payload_work_unit.resolve()
    payload_manifest = json.loads(
        (payload_root / "manifest.json").read_text(encoding="utf-8")
    )
    work_unit = int(payload_manifest["work_unit"])
    output = (
        args.output.resolve()
        if args.output
        else Path(config.artifacts.output_root).resolve()
        / "final"
        / f"work_unit_{work_unit:04d}"
    )
    output.mkdir(parents=True, exist_ok=True)
    with _output_materialization_lock(output):
        return _main_unlocked(args)


if __name__ == "__main__":
    raise SystemExit(main())
