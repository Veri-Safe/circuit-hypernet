"""Frozen block-output summaries and train-only signed PCA for Hidden397."""
from __future__ import annotations

import time
from typing import Sequence

import torch

from ..circuit.traces import CircuitTrace


def pool_block_output(output: torch.Tensor, prompt_lengths, target_lengths):
    """Pool [0,P-2] and [P-1,P+G-2], excluding all right padding."""
    if output.ndim != 3:
        raise ValueError("Expected batch, sequence, hidden block output")
    p = torch.as_tensor(prompt_lengths, device=output.device)
    g = torch.as_tensor(target_lengths, device=output.device)
    if p.shape != (output.shape[0],) or g.shape != p.shape or p.is_floating_point() or g.is_floating_point():
        raise ValueError("Replay lengths must be one integer per batch row")
    if (p < 1).any() or (g < 1).any() or (p + g - 1 > output.shape[1]).any():
        raise ValueError("Invalid replay boundaries")
    positions = torch.arange(output.shape[1], device=output.device)[None, :]
    context = positions < (p - 1)[:, None]
    prediction = (positions >= (p - 1)[:, None]) & (positions < (p + g - 1)[:, None])
    values = output.float()
    return torch.stack([
        values.masked_fill(~mask[:, :, None], 0).sum(1) / mask.sum(1).clamp_min(1)[:, None]
        for mask in (context, prediction)
    ], dim=1)


@torch.inference_mode()
def extract_hidden_summary(model, traces: Sequence[CircuitTrace], *, verify_tokens=False):
    """No reference-answer argument: only validated Base-generated trace tokens."""
    if not traces:
        raise ValueError("Empty trace batch")
    for trace in traces:
        trace.validate()
    device = next(model.parameters()).device
    lengths = [len(t.replay_token_ids) for t in traces]
    tokens = torch.zeros((len(traces), max(lengths)), dtype=torch.long, device=device)
    for i, trace in enumerate(traces):
        tokens[i, :lengths[i]] = torch.tensor(trace.replay_token_ids, device=device)
    blocks = list(model.transformer.h)
    if len(blocks) != 8:
        raise ValueError("Hidden397 requires all eight frozen Base blocks")
    summaries = [None] * len(blocks)
    handles = []
    for index, block in enumerate(blocks):
        def capture(_module, _inputs, output, index=index):
            if not isinstance(output, torch.Tensor) or output.shape[-1] != 2048:
                raise ValueError("Hidden397 requires 2048-dimensional block outputs")
            summaries[index] = pool_block_output(
                output, [t.condition_length for t in traces], [t.target_count for t in traces]
            )
        handles.append(block.register_forward_hook(capture))
    try:
        logits = model(tokens)[0]
    finally:
        for handle in handles:
            handle.remove()
    if any(value is None for value in summaries):
        raise RuntimeError("A Transformer block output was not captured")
    summary = torch.stack(summaries, dim=1).flatten(1)
    if not torch.isfinite(summary).all():
        raise ValueError("Nonfinite block summary")
    parity = []
    if verify_tokens:
        for i, trace in enumerate(traces):
            start = trace.condition_length - 1
            predicted = logits[i, start:start + trace.target_count].argmax(-1).tolist()
            parity.append(dict(event_key=trace.event_key, prompt_length=trace.condition_length,
                               generated_length=trace.target_count,
                               teacher_forced_argmax_matches=predicted == list(trace.generated_token_ids)))
    return summary, parity


def apply_projection(raw, projection):
    centered = (raw.float() - projection['mean']) / projection['scale']
    return (centered @ projection['components']) * projection['global_scale']


def center_and_scale(raw):
    """Fit coordinate centers and one RMS per layer/segment on supplied rows."""
    if raw.ndim != 2 or raw.shape[1] != 32768 or not torch.isfinite(raw).all():
        raise ValueError("Expected finite 32768-dimensional training summaries")
    mean = raw.float().mean(0)
    centered = (raw.float() - mean).reshape(-1, 16, 2048)
    group_scale = centered.square().mean(dim=(0, 2)).sqrt()
    group_scale = torch.where(group_scale > 0, group_scale, torch.ones_like(group_scale))
    scale = group_scale.repeat_interleave(2048)
    return mean, scale, centered.flatten(1) / scale


@torch.inference_mode()
def fit_projection(raw, circuit, *, seed=20261202, width=397, oversampling=32, niter=4):
    if raw.shape[1] != 32768 or raw.shape[0] != 16384 or circuit.shape != (16384, 397):
        raise ValueError("PCA fit requires exactly 4096 training samples per atomic family")
    if not torch.isfinite(circuit).all() or width != 397 or oversampling < 0 or niter < 0:
        raise ValueError("Invalid frozen PCA parameters or Circuit values")
    if raw.is_cuda:
        torch.cuda.synchronize()
    start = time.perf_counter()
    mean, scale, normalized = center_and_scale(raw)
    total_ss = normalized.double().square().sum()
    devices = [raw.device.index] if raw.is_cuda else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        _, singular, components = torch.pca_lowrank(normalized, q=width + oversampling, center=False, niter=niter)
    components = components[:, :width].contiguous()
    # Fix the otherwise arbitrary PCA sign by the largest absolute loading.
    leading = components.abs().argmax(0)
    signs = components[leading, torch.arange(width, device=raw.device)].sign()
    components *= signs
    projected = normalized @ components
    target_rms = circuit.float().square().mean().sqrt()
    projected_rms = projected.square().mean().sqrt()
    if not (target_rms > 0 and projected_rms > 0):
        raise ValueError("Degenerate PCA or Circuit scale")
    tolerance = singular[0] * max(raw.shape) * torch.finfo(normalized.dtype).eps
    retained_rank = int((singular[:width] > tolerance).sum())
    if retained_rank != width:
        raise ValueError(f"PCA projection rank {retained_rank} is less than {width}")
    projection = dict(mean=mean, scale=scale, components=components,
                      global_scale=target_rms / projected_rms)
    if raw.is_cuda:
        torch.cuda.synchronize()
    metadata = dict(algorithm='torch.pca_lowrank', torch_version=torch.__version__, seed=seed,
                    q=width + oversampling, niter=niter, center=False, whiten=False,
                    fit_count=len(raw), dimensions=32768, retained_rank=retained_rank,
                    retained_variance_fraction=float(singular[:width].double().square().sum() / total_ss),
                    input_circuit_rms=float(target_rms), projected_unscaled_rms=float(projected_rms),
                    global_scale=float(projection['global_scale']), fit_wall_seconds=time.perf_counter()-start,
                    scale_definition='RMS of centered coordinates across samples and hidden width for each layer and segment',
                    sign_rule='largest absolute component loading positive')
    return projection, metadata


def projection_inputs(run_dir):
    from ..generate import digest
    from ..train import checkpoint_path

    data = run_dir / "data"
    return dict(base=digest(checkpoint_path(run_dir, "Base", "base")),
                tokenizer=digest(data / "tokenizer.model"),
                training=digest(data / "atomic.jsonl"),
                circuit=digest(data / "atomic.vectors.pt"))


def verify_projection(run_dir):
    import json
    from ..generate import digest

    path = run_dir / "data/hidden_projection.pt"
    stamp = json.loads(path.with_suffix(".json").read_bytes())
    if stamp["inputs"] != projection_inputs(run_dir) or stamp["projection"] != digest(path):
        raise ValueError("Hidden projection no longer matches its training inputs")
    return stamp["projection"]


def verify_hidden(source, run_dir):
    import json
    from ..generate import digest

    stamp = json.loads(source.with_suffix(".hidden.json").read_bytes())
    if (stamp["projection"] != verify_projection(run_dir) or stamp["rows"] != digest(source)
            or stamp["features"] != digest(source.with_suffix(".hidden.pt"))):
        raise ValueError(f"Hidden features no longer match {source}")
