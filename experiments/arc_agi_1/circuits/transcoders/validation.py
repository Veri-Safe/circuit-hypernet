from __future__ import annotations

import contextlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from torch import Tensor

from .activations import load_frozen_step399, qwen_layers
from .checkpoint import load_weight_snapshot
from .config import NvarcTranscoderConfig, PinnedHfBaseConfig
from .identity import (
    load_or_create_base_identity,
    load_or_create_native_identity,
    semantic_sha256,
    sha256_file,
)
from .model import ReLUTranscoder
from .traces import iter_trace_records, load_trace_manifest, write_json_atomic


@dataclass
class FeatureActivity:
    d_feature: int
    window_tokens: int = 10_000_000

    def __post_init__(self) -> None:
        self.seen = 0
        self.ever_fired = torch.zeros(self.d_feature, dtype=torch.bool)
        self.last_fire = torch.full((self.d_feature,), -1, dtype=torch.int64)

    def update(self, features: Tensor) -> None:
        active = features.gt(0)
        count = int(active.shape[0])
        if count == 0:
            return
        active_any = active.any(dim=0)
        active_any_cpu = active_any.cpu()
        self.ever_fired |= active_any_cpu
        if active_any.any():
            reverse_offset = active.flip(0).to(torch.int8).argmax(dim=0)
            local_last = count - 1 - reverse_offset
            ids = active_any.nonzero(as_tuple=False).flatten()
            self.last_fire[ids.cpu()] = (self.seen + local_last[ids]).cpu()
        self.seen += count

    def summary(self) -> dict[str, float | int]:
        cutoff = max(0, self.seen - self.window_tokens)
        rolling_active = self.last_fire.ge(cutoff)
        return {
            "activity_tokens": self.seen,
            "never_fired_fraction": float((~self.ever_fired).float().mean()),
            "rolling_dead_fraction": float((~rolling_active).float().mean()),
            "rolling_window_tokens": min(self.seen, self.window_tokens),
        }


@dataclass
class ReconstructionStats:
    token_count: int
    reconstruction_sum: float
    sparsity_sum: float
    squared_target_sum: float
    target_sum: Tensor
    l0: Tensor


class _ReplacementHook:
    def __init__(
        self,
        transcoder: ReLUTranscoder,
        evaluation_mask: Tensor,
        activity: FeatureActivity,
        *,
        chunk_size: int,
        matrix_compute: str,
    ) -> None:
        self.transcoder = transcoder
        self.evaluation_mask = evaluation_mask
        self.activity = activity
        self.chunk_size = int(chunk_size)
        self.matrix_compute = matrix_compute
        self.stats: ReconstructionStats | None = None

    def __call__(self, _module: Any, args: tuple[Any, ...], output: Any) -> Any:
        original = output[0] if isinstance(output, tuple) else output
        x = args[0]
        if x.shape != original.shape or x.shape[0] != 1:
            raise ValueError("Validation expects one unpadded trace row per forward")
        flat_x = x[0]
        flat_y = original[0]
        if self.evaluation_mask.shape != flat_x.shape[:1]:
            raise ValueError("Validation mask does not align with model tokens")

        decoder_norms = torch.linalg.vector_norm(self.transcoder.W_dec.float(), dim=1)
        reconstructed = torch.empty_like(flat_y)
        reconstruction_sum = 0.0
        sparsity_sum = 0.0
        squared_target_sum = 0.0
        target_sum = torch.zeros(flat_y.shape[-1], dtype=torch.float64)
        l0_parts: list[Tensor] = []
        token_count = 0
        for start in range(0, flat_x.shape[0], self.chunk_size):
            end = min(start + self.chunk_size, flat_x.shape[0])
            chunk_x = flat_x[start:end]
            if self.matrix_compute == "fp32_tf32":
                chunk_x = chunk_x.float()
                compute_context: Any = contextlib.nullcontext()
            else:
                compute_context = torch.autocast(
                    device_type=flat_x.device.type, dtype=torch.bfloat16
                )
            with compute_context:
                y_hat, features = self.transcoder(chunk_x)
            reconstructed[start:end].copy_(y_hat.to(flat_y.dtype))
            selected = self.evaluation_mask[start:end]
            if selected.any():
                selected_y = flat_y[start:end][selected].float()
                selected_y_hat = y_hat[selected].float()
                selected_features = features[selected].float()
                error = selected_y_hat - selected_y
                reconstruction_sum += float(error.square().sum().double().cpu())
                sparsity_sum += float(
                    (
                        8.0
                        * torch.tanh(4.0 * selected_features * decoder_norms[None, :])
                        .sum(dim=-1)
                        .sum()
                    )
                    .double()
                    .cpu()
                )
                squared_target_sum += float(selected_y.square().sum().double().cpu())
                target_sum += selected_y.double().sum(dim=0).cpu()
                l0_parts.append(selected_features.gt(0).sum(dim=-1).cpu())
                self.activity.update(selected_features)
                token_count += int(selected_y.shape[0])
            del y_hat, features
        if token_count <= 0:
            raise ValueError("Validation row has no eligible assistant-output tokens")
        self.stats = ReconstructionStats(
            token_count=token_count,
            reconstruction_sum=reconstruction_sum,
            sparsity_sum=sparsity_sum,
            squared_target_sum=squared_target_sum,
            target_sum=target_sum,
            l0=torch.cat(l0_parts).float(),
        )
        replacement = reconstructed.unsqueeze(0)
        if isinstance(output, tuple):
            return (replacement, *output[1:])
        return replacement


def _row_metrics(
    *,
    dataset_index: int,
    puzzle_name: str | None,
    baseline_logits: Tensor,
    replaced_logits: Tensor,
    target_mask: Tensor,
    stats: ReconstructionStats,
) -> dict[str, Any]:
    target_positions = target_mask.nonzero(as_tuple=False).flatten()
    target_positions = target_positions[target_positions.gt(0)]
    if target_positions.numel() == 0:
        raise ValueError("Validation row has no causal assistant target positions")
    prediction_positions = target_positions - 1
    baseline_logp = torch.log_softmax(
        baseline_logits[0].index_select(0, prediction_positions).float(), dim=-1
    )
    replaced_logp = torch.log_softmax(
        replaced_logits[0].index_select(0, prediction_positions).float(), dim=-1
    )
    baseline_p = baseline_logp.exp()
    kl_values = (baseline_p * (baseline_logp - replaced_logp)).sum(dim=-1)

    centered_ss = stats.squared_target_sum - float(
        stats.target_sum.square().sum() / stats.token_count
    )
    centered_ss = max(centered_ss, 0.0)
    if centered_ss <= 1e-12:
        raise ValueError("Validation row has zero MLP-output variance; FVU is undefined")
    fvu = stats.reconstruction_sum / centered_ss
    l0 = stats.l0.numpy()
    reconstruction = stats.reconstruction_sum / stats.token_count
    sparsity = stats.sparsity_sum / stats.token_count
    result = {
        "dataset_index": int(dataset_index),
        "puzzle_name": puzzle_name,
        "tokens": stats.token_count,
        "kl_tokens": int(target_positions.numel()),
        "objective": reconstruction + sparsity,
        "reconstruction": reconstruction,
        "sparsity": sparsity,
        "mse": stats.reconstruction_sum / (stats.token_count * stats.target_sum.numel()),
        "fvu": fvu,
        "explained_variance": 1.0 - fvu,
        "replacement_kl": float(kl_values.mean().double().cpu()),
        "l0_mean": float(np.mean(l0)),
        "l0_median": float(np.median(l0)),
        "l0_p95": float(np.percentile(l0, 95)),
    }
    invalid = {
        key: value
        for key, value in result.items()
        if isinstance(value, float) and not math.isfinite(value)
    }
    if invalid:
        raise FloatingPointError(f"Non-finite validation metrics: {invalid}")
    return result


def _mean(rows: list[dict[str, Any]], key: str) -> float:
    return float(np.mean([float(row[key]) for row in rows]))


def _load_native_model_and_mapping(
    config: NvarcTranscoderConfig, *, device: torch.device
) -> tuple[Any, dict[int, int]]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    mapping_path = Path(config.base.tokenizer) / "nvarc_16t_token_mapping.json"
    raw = json.loads(mapping_path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        mapping = {int(item["new_id"]): int(item["original_id"]) for item in raw}
    elif isinstance(raw, dict) and isinstance(raw.get("mapping"), list):
        mapping = {
            int(item["new_id"]): int(item["original_id"]) for item in raw["mapping"]
        }
    elif isinstance(raw, dict):
        mapping = {int(key): int(value) for key, value in raw.items()}
    else:
        raise ValueError(f"Unsupported 16-token mapping format: {mapping_path}")
    if set(mapping) != set(range(16)):
        raise ValueError("Native-reference mapping must cover exactly the 16 cut tokens")
    native_tokenizer = AutoTokenizer.from_pretrained(
        config.model.native_model, use_fast=True, local_files_only=True
    )
    cut_tokenizer = AutoTokenizer.from_pretrained(
        config.base.tokenizer, use_fast=True, local_files_only=True
    )
    mismatches = {
        new_id: {
            "cut": cut_tokenizer.convert_ids_to_tokens(new_id),
            "native": native_tokenizer.convert_ids_to_tokens(original_id),
        }
        for new_id, original_id in mapping.items()
        if cut_tokenizer.convert_ids_to_tokens(new_id)
        != native_tokenizer.convert_ids_to_tokens(original_id)
    }
    if mismatches:
        raise ValueError(f"Native tokenizer mapping changed: {mismatches}")
    model = AutoModelForCausalLM.from_pretrained(
        config.model.native_model,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        local_files_only=True,
    )
    if (
        int(model.config.hidden_size) != config.model.d_model
        or int(model.config.num_hidden_layers) != config.model.num_layers
    ):
        raise ValueError("Native public Qwen model does not match the transcoder shape")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.to(device).eval()
    model.config.use_cache = False
    return model, mapping


def _adapted_reference_scope(config: NvarcTranscoderConfig) -> str:
    if isinstance(config.base, PinnedHfBaseConfig):
        return f"frozen_{config.base.label}_token_paired"
    return "frozen_rearc_step399_token_paired"


def validate_candidate(
    config: NvarcTranscoderConfig,
    *,
    layer: int,
    snapshot: str | Path,
    output_dir: str | Path,
    device: torch.device,
    chunk_size: int = 128,
    progress_every: int = 25,
    progress: Callable[[dict[str, Any]], None] | None = None,
    native_reference: bool = False,
) -> dict[str, Any]:
    if device.type != "cuda":
        raise RuntimeError("Production NVARC validation requires CUDA")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if config.training.matrix_compute == "fp32_tf32":
        torch.backends.cuda.matmul.allow_tf32 = True

    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    base_identity = load_or_create_base_identity(
        config, destination=Path(config.model.output_root) / "base_identity.json"
    )
    base_sha = semantic_sha256(base_identity)
    trace_manifest = load_trace_manifest(
        config.traces.validation_root,
        expected_rows=config.data.expected_validation_rows,
        expected_events=config.data.expected_validation_events,
        expected_base_identity_sha256=base_sha,
        expected_config_sha256=config.semantic_sha256,
    )
    transcoder, snapshot_manifest = load_weight_snapshot(snapshot)
    expected_snapshot = {
        "layer": layer,
        "config_sha256": config.semantic_sha256,
        "base_identity_sha256": base_sha,
    }
    mismatches = {
        key: {"expected": expected, "actual": snapshot_manifest.get(key)}
        for key, expected in expected_snapshot.items()
        if snapshot_manifest.get(key) != expected
    }
    if mismatches:
        raise ValueError(f"Validation snapshot identity mismatch: {mismatches}")
    transcoder.to(device=device, dtype=torch.float32).eval()
    if native_reference:
        native_identity = load_or_create_native_identity(
            config,
            destination=Path(config.model.output_root) / "native_identity.json",
        )
        model, native_mapping = _load_native_model_and_mapping(config, device=device)
    else:
        model, _tokenizer = load_frozen_step399(
            config.base.hf_checkpoint, config.base.tokenizer, device=device
        )
        native_mapping = None
        native_identity = None
    mlp = qwen_layers(model)[layer].mlp
    activity = FeatureActivity(config.model.d_feature)
    rows: list[dict[str, Any]] = []
    all_l0: list[np.ndarray] = []

    for record_number, record in enumerate(
        iter_trace_records(config.traces.validation_root), start=1
    ):
        row_input_ids = (
            tuple(native_mapping[token_id] for token_id in record.input_ids)
            if native_mapping is not None
            else record.input_ids
        )
        input_ids = torch.tensor(row_input_ids, device=device, dtype=torch.long)[None, :]
        attention_mask = torch.ones_like(input_ids)
        target_mask = torch.tensor(
            record.assistant_target_mask, device=device, dtype=torch.bool
        )
        with torch.inference_mode():
            baseline = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                return_dict=True,
            ).logits
            replacement_hook = _ReplacementHook(
                transcoder,
                target_mask,
                activity,
                chunk_size=chunk_size,
                matrix_compute=config.training.matrix_compute,
            )
            handle = mlp.register_forward_hook(replacement_hook, with_kwargs=False)
            try:
                replaced = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                    return_dict=True,
                ).logits
            finally:
                handle.remove()
        if replacement_hook.stats is None:
            raise RuntimeError("MLP replacement hook did not execute")
        all_l0.append(replacement_hook.stats.l0.numpy())
        rows.append(
            _row_metrics(
                dataset_index=record.dataset_index,
                puzzle_name=record.puzzle_name,
                baseline_logits=baseline,
                replaced_logits=replaced,
                target_mask=target_mask,
                stats=replacement_hook.stats,
            )
        )
        if progress and (record_number % progress_every == 0):
            progress(
                {
                    "phase": "validation",
                    "layer": layer,
                    "candidate": Path(snapshot).name,
                    "rows_complete": record_number,
                    "rows_total": config.data.expected_validation_rows,
                }
            )
        del input_ids, attention_mask, baseline, replaced

    if len(rows) != config.data.expected_validation_rows:
        raise RuntimeError("Validation trace ended before the expected row count")
    pooled_l0 = np.concatenate(all_l0)
    row_path = root / "rows.jsonl"
    temporary = row_path.with_name(row_path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n")
    temporary.replace(row_path)
    summary = {
        "format": (
            "nvarc_transcoder_native_reference_v1"
            if native_reference
            else "nvarc_transcoder_validation_v1"
        ),
        "layer": layer,
        "candidate": Path(snapshot).resolve().name,
        "snapshot": str(Path(snapshot).resolve()),
        "snapshot_sha256": sha256_file(Path(snapshot) / "transcoder.safetensors"),
        "snapshot_manifest": snapshot_manifest,
        "config_sha256": config.semantic_sha256,
        "base_identity_sha256": base_sha,
        "validation_trace_manifest_sha256": semantic_sha256(trace_manifest),
        "rows": len(rows),
        "events": config.data.expected_validation_events,
        "tokens": int(sum(row["tokens"] for row in rows)),
        "objective": _mean(rows, "objective"),
        "reconstruction": _mean(rows, "reconstruction"),
        "sparsity": _mean(rows, "sparsity"),
        "mse": _mean(rows, "mse"),
        "fvu": _mean(rows, "fvu"),
        "explained_variance": _mean(rows, "explained_variance"),
        "replacement_kl": _mean(rows, "replacement_kl"),
        "l0_mean": float(np.mean(pooled_l0)),
        "l0_median": float(np.median(pooled_l0)),
        "l0_p95": float(np.percentile(pooled_l0, 95)),
        **activity.summary(),
        "row_metrics": str(row_path),
        "status": "complete",
        "reference_scope": (
            "native_qwen3_4b_row_aggregate_non_token-paired"
            if native_reference
            else _adapted_reference_scope(config)
        ),
        "native_identity_sha256": (
            semantic_sha256(native_identity) if native_identity is not None else None
        ),
    }
    write_json_atomic(root / "summary.json", summary)
    (root / "COMPLETE").write_text("ok\n", encoding="ascii")
    return summary


def validate_candidate_set(
    config: NvarcTranscoderConfig,
    *,
    layer: int,
    candidates: Sequence[tuple[str | Path, str | Path]],
    device: torch.device,
    chunk_size: int = 128,
    progress_every: int = 25,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    if device.type != "cuda":
        raise RuntimeError("Production NVARC validation requires CUDA")
    if chunk_size <= 0 or not candidates:
        raise ValueError("Candidate-set validation requires candidates and positive chunk_size")
    if config.training.matrix_compute == "fp32_tf32":
        torch.backends.cuda.matmul.allow_tf32 = True

    base_identity = load_or_create_base_identity(
        config, destination=Path(config.model.output_root) / "base_identity.json"
    )
    base_sha = semantic_sha256(base_identity)
    trace_manifest = load_trace_manifest(
        config.traces.validation_root,
        expected_rows=config.data.expected_validation_rows,
        expected_events=config.data.expected_validation_events,
        expected_base_identity_sha256=base_sha,
        expected_config_sha256=config.semantic_sha256,
    )
    trace_manifest_sha = semantic_sha256(trace_manifest)
    records = tuple(iter_trace_records(config.traces.validation_root))
    if len(records) != config.data.expected_validation_rows:
        raise RuntimeError("Validation trace ended before the expected row count")
    model, _tokenizer = load_frozen_step399(
        config.base.hf_checkpoint, config.base.tokenizer, device=device
    )
    mlp = qwen_layers(model)[layer].mlp

    baseline_logits: list[Tensor] = []
    for record_number, record in enumerate(records, start=1):
        input_ids = torch.tensor(
            record.input_ids, device=device, dtype=torch.long
        ).unsqueeze(0)
        attention_mask = torch.ones_like(input_ids)
        with torch.inference_mode():
            baseline = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                return_dict=True,
            ).logits
        baseline_logits.append(baseline.cpu())
        if progress and record_number % progress_every == 0:
            progress(
                {
                    "phase": "validation_shared_baseline",
                    "layer": layer,
                    "rows_complete": record_number,
                    "rows_total": len(records),
                }
            )
        del input_ids, attention_mask, baseline

    results: list[dict[str, Any]] = []
    for snapshot_value, output_value in candidates:
        snapshot = Path(snapshot_value).resolve()
        root = Path(output_value).resolve()
        root.mkdir(parents=True, exist_ok=True)
        transcoder, snapshot_manifest = load_weight_snapshot(snapshot)
        expected_snapshot = {
            "layer": layer,
            "config_sha256": config.semantic_sha256,
            "base_identity_sha256": base_sha,
        }
        mismatches = {
            key: {"expected": expected, "actual": snapshot_manifest.get(key)}
            for key, expected in expected_snapshot.items()
            if snapshot_manifest.get(key) != expected
        }
        if mismatches:
            raise ValueError(f"Validation snapshot identity mismatch: {mismatches}")
        transcoder.to(device=device, dtype=torch.float32).eval()
        activity = FeatureActivity(config.model.d_feature)
        rows: list[dict[str, Any]] = []
        all_l0: list[np.ndarray] = []

        for record_number, (record, baseline_cpu) in enumerate(
            zip(records, baseline_logits, strict=True), start=1
        ):
            input_ids = torch.tensor(
                record.input_ids, device=device, dtype=torch.long
            ).unsqueeze(0)
            attention_mask = torch.ones_like(input_ids)
            target_mask = torch.tensor(
                record.assistant_target_mask, device=device, dtype=torch.bool
            )
            replacement_hook = _ReplacementHook(
                transcoder,
                target_mask,
                activity,
                chunk_size=chunk_size,
                matrix_compute=config.training.matrix_compute,
            )
            handle = mlp.register_forward_hook(replacement_hook, with_kwargs=False)
            try:
                with torch.inference_mode():
                    replaced = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        use_cache=False,
                        return_dict=True,
                    ).logits
            finally:
                handle.remove()
            if replacement_hook.stats is None:
                raise RuntimeError("MLP replacement hook did not execute")
            all_l0.append(replacement_hook.stats.l0.numpy())
            rows.append(
                _row_metrics(
                    dataset_index=record.dataset_index,
                    puzzle_name=record.puzzle_name,
                    baseline_logits=baseline_cpu.to(device),
                    replaced_logits=replaced,
                    target_mask=target_mask,
                    stats=replacement_hook.stats,
                )
            )
            if progress and record_number % progress_every == 0:
                progress(
                    {
                        "phase": "validation",
                        "layer": layer,
                        "candidate": snapshot.name,
                        "rows_complete": record_number,
                        "rows_total": len(records),
                    }
                )
            del input_ids, attention_mask, target_mask, replaced

        pooled_l0 = np.concatenate(all_l0)
        row_path = root / "rows.jsonl"
        temporary = row_path.with_name(row_path.name + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n")
        temporary.replace(row_path)
        summary = {
            "format": "nvarc_transcoder_validation_v1",
            "layer": layer,
            "candidate": snapshot.name,
            "snapshot": str(snapshot),
            "snapshot_sha256": sha256_file(snapshot / "transcoder.safetensors"),
            "snapshot_manifest": snapshot_manifest,
            "config_sha256": config.semantic_sha256,
            "base_identity_sha256": base_sha,
            "validation_trace_manifest_sha256": trace_manifest_sha,
            "rows": len(rows),
            "events": config.data.expected_validation_events,
            "tokens": int(sum(row["tokens"] for row in rows)),
            "objective": _mean(rows, "objective"),
            "reconstruction": _mean(rows, "reconstruction"),
            "sparsity": _mean(rows, "sparsity"),
            "mse": _mean(rows, "mse"),
            "fvu": _mean(rows, "fvu"),
            "explained_variance": _mean(rows, "explained_variance"),
            "replacement_kl": _mean(rows, "replacement_kl"),
            "l0_mean": float(np.mean(pooled_l0)),
            "l0_median": float(np.median(pooled_l0)),
            "l0_p95": float(np.percentile(pooled_l0, 95)),
            **activity.summary(),
            "row_metrics": str(row_path),
            "status": "complete",
            "reference_scope": _adapted_reference_scope(config),
            "native_identity_sha256": None,
            "shared_baseline_forward": True,
        }
        write_json_atomic(root / "summary.json", summary)
        (root / "COMPLETE").write_text("ok\n", encoding="ascii")
        results.append(summary)
        del transcoder
        torch.cuda.empty_cache()
    return results
