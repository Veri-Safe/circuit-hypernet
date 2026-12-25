"""Build a run-local circuit extractor and row-aligned Lean features."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from sentencepiece import SentencePieceProcessor

from ..generate import digest
from ..protocol import ALL_TASKS
from ..train import checkpoint_path, load_model
from .descriptor_v2_397 import fixed_log1p_397, vectorize_payload_v2_397
from .payload_v2 import payload_v2_from_v1
from .pilot import materialize_prepared_graph, prepare_cached_graph
from .traces import (CircuitTrace, balanced_trace_stream_batched, greedy_generated_token_ids,
                     read_trace_chunk, trace_event_key, write_trace_chunk)
from .transcoder import canonicalize_transcoder
from .transcoder_training import load_transcoder_checkpoint, train_transcoder_layer

TOKENS = 10_000_000
WIDTH = 16_384
PROGRESS = (90, 100, 100, 100, 100, 100, 100, 90)


def identity(*values):
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def recipe(run_dir):
    if (run_dir / "data/.smoke").exists():
        raise ValueError("Circuit extraction needs the full Base architecture")
    return identity("balanced-v1", TOKENS, WIDTH, PROGRESS,
                    digest(checkpoint_path(run_dir, "Base", "base")),
                    digest(run_dir / "data/tokenizer.model"))


def atomic_save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        tmp = Path(temp.name)
    try:
        if path.suffix == ".json":
            tmp.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")
        else:
            torch.save(value, tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def base(run_dir, device):
    model = load_model(run_dir, "Base", "base", "", device)
    tok = SentencePieceProcessor(model_file=str(run_dir / "data/tokenizer.model"))
    return model.float().requires_grad_(False).eval(), tok


def traces(run_dir, device):
    root = run_dir / "circuit/traces"
    key = recipe(run_dir)
    root.mkdir(parents=True, exist_ok=True)
    model, tok = base(run_dir, device)
    totals, offsets = Counter(), Counter()
    count = 0
    for path in sorted(root.glob("chunk-*.safetensors")):
        if path.name != f"chunk-{count:07d}.safetensors":
            raise ValueError("Incomplete trace sequence")
        for trace in checked_chunk(path, key):
            totals[trace.task_type] += trace.eligible_tokens
            offsets[trace.task_type] += 1
        count += 1
    stream = balanced_trace_stream_batched(
        model, tok, tasks=ALL_TASKS, seed_base=555555000, tokens_per_task=TOKENS,
        device=device, generation_batch_size=128, generation_pool_size=2048,
        teacher_forced_verify_all=True, canonical_regeneration_interval=4096,
        start_offsets=offsets, initial_totals=totals.copy())
    batch = []
    for trace in stream:
        totals[trace.task_type] += trace.eligible_tokens
        batch.append(trace)
        if len(batch) == 512:
            write_trace_chunk(root / f"chunk-{count:07d}.safetensors", batch, config_sha256=key)
            batch = []
            count += 1
    if batch:
        write_trace_chunk(root / f"chunk-{count:07d}.safetensors", batch, config_sha256=key)
        count += 1
    if totals != Counter({task: TOKENS for task in ALL_TASKS}):
        raise ValueError(f"Unexpected trace quotas {totals}")
    atomic_save(root / "complete.json", dict(key=key, chunks=count))


def checked_chunk(path, key):
    metadata = json.loads(path.with_suffix(".safetensors.json").read_bytes())
    if metadata["config_sha256"] != key:
        raise ValueError(f"Trace does not match the current run: {path}")
    return read_trace_chunk(path)


def train_bank(run_dir, device, layer):
    key = recipe(run_dir)
    root = run_dir / "circuit/traces"
    manifest = json.loads((root / "complete.json").read_bytes())
    if manifest["key"] != key:
        raise ValueError("Trace inputs have changed")
    model, _ = base(run_dir, device)
    for index in range(8) if layer is None else [layer]:
        output = run_dir / f"circuit/layer-{index}"
        candidates = sorted((output / "candidates").glob("p*.pt"))
        if (output / "latest.pt").is_file():
            if json.loads((output / "manifest.json").read_bytes())["config_sha256"] != key:
                raise ValueError("Use a new run directory after changing the Base model")
            continue
        stream = (trace for i in range(manifest["chunks"])
                  for trace in checked_chunk(root / f"chunk-{i:07d}.safetensors", key))
        train_transcoder_layer(model, stream, layer=index, d_feature=WIDTH, seed=42,
                               learning_rate=2e-5, output_dir=output, device=device,
                               config_sha256=key, total_tokens=TOKENS * len(ALL_TASKS),
                               resume_path=candidates[-1] if candidates else None)


def weights(run_dir):
    return [run_dir / f"circuit/layer-{i}/candidates/p{pct:03d}.pt"
            for i, pct in enumerate(PROGRESS)]


def extractor_id(run_dir):
    return identity("graph-v1", recipe(run_dir), [digest(p) for p in weights(run_dir)])


def load_extractors(run_dir, device):
    run_dir = Path(run_dir)
    device = torch.device(device)
    key = recipe(run_dir)
    model, tokenizer = base(run_dir, device)
    bank = []
    for i, path in enumerate(weights(run_dir)):
        tc, checkpoint = load_transcoder_checkpoint(path, device=device)
        config = checkpoint["manifest"]
        if (config["config_sha256"], config["layer"], config["d_feature"]) != (key, i, WIDTH):
            raise ValueError(f"Layer {i} does not match the current run")
        normalized, _ = canonicalize_transcoder(tc)
        bank.append(normalized.requires_grad_(False).eval())
        del tc, checkpoint
    model.extractor_id = extractor_id(run_dir)
    return model, tokenizer, tuple(bank)


def graph_for(model, tokenizer, transcoders, row, device):
    """Generate a trajectory from the query alone. Labels only identify rows."""
    device = torch.device(device)
    prompt = tuple(tokenizer.encode(row["query"]))
    generated = greedy_generated_token_ids(
        model, tokenizer, prompt_token_ids=prompt, device=device, context_length=128,
        max_new_tokens=50, stop_markers=("proof complete", "no goals"))
    task = row.get("task", row.get("task_type", "S_id"))
    meta = dict(task_type=task if task in ALL_TASKS else "S_id", seed=int(row.get("seed", 0)),
                prompt_token_ids=prompt, generated_token_ids=generated)
    trace = CircuitTrace(event_key=trace_event_key(**meta), **meta)
    trace.validate(context_length=128)
    prepared = prepare_cached_graph(model, transcoders, trace, device=device, feature_budget=512,
                                    queue_size=640, row_batch_size=64, max_cache_bytes=None)
    graph = materialize_prepared_graph(
        prepared, event_key=trace.event_key, artifact_id=identity(model.extractor_id, trace.event_key),
        condition_length=trace.condition_length, d_feature=WIDTH, node_threshold=0.9,
        edge_threshold=0.99, max_selected_dense_bytes=None)
    return payload_v2_from_v1(graph.payload, archive_identity_sha256=model.extractor_id,
                              n_layers=8, d_feature=WIDTH)



def verify_vectors(path, run_dir):
    path = Path(path)
    meta = json.loads(path.with_suffix(".vectors.json").read_bytes())
    if (meta["input"] != digest(path) or meta["extractor"] != extractor_id(Path(run_dir))
            or meta["vectors"] != digest(path.with_suffix(".vectors.pt"))):
        raise ValueError(f"Stale features for {path}. Rebuild with prepare.py vectors.")


def vectors(run_dir, path, device, *, workers=1, rank=0, merge=False, chunk_size=256):
    if workers < 1 or not 0 <= rank < workers or chunk_size < 1:
        raise ValueError("Invalid partition or chunk size")
    source = digest(path)
    bank_id = extractor_id(run_dir)
    folder = path.parent / ".vector-parts" / identity(source, bank_id, chunk_size)
    with path.open("rb") as stream:
        count = sum(1 for _ in stream)
    if not count:
        raise ValueError(f"Empty input {path}")
    parts = range(0, count, chunk_size)
    if not merge:
        extractors = None
        with path.open(encoding="utf-8") as stream:
            for index, start in enumerate(parts):
                part = folder / f"{index}.pt"
                lines = [next(stream) for _ in range(min(chunk_size, count - start))]
                if index % workers != rank or part.exists():
                    continue
                if extractors is None:
                    extractors = load_extractors(run_dir, device)
                rows = []
                for line in lines:
                    graph = graph_for(*extractors, json.loads(line), device)
                    raw = vectorize_payload_v2_397(graph, n_layers=8, d_feature=WIDTH)
                    rows.append(fixed_log1p_397(raw))
                atomic_save(part, torch.stack(rows))
                print(f"{path.name} rows {start}..{start + len(rows) - 1}", flush=True)
        if workers > 1:
            return
    merged = torch.empty((count, 397), dtype=torch.float32)
    for index, start in enumerate(parts):
        values = torch.load(folder / f"{index}.pt", map_location="cpu", weights_only=True)
        dest = merged[start:start + chunk_size]
        if values.shape != dest.shape or values.dtype != dest.dtype or not torch.isfinite(values).all():
            raise ValueError(f"Corrupt vector part {index}")
        dest.copy_(values)
    if source != digest(path) or bank_id != extractor_id(run_dir):
        raise ValueError("Inputs changed during extraction")
    target = path.with_suffix(".vectors.pt")
    atomic_save(target, merged)
    atomic_save(path.with_suffix(".vectors.json"),
                dict(input=source, extractor=bank_id, vectors=digest(target), count=count))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("traces", "transcoders", "vectors"))
    parser.add_argument("--run-dir", type=Path, default=Path("runs/lean"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--layer", type=int, choices=range(8))
    parser.add_argument("--input", type=Path, nargs="+", help="One or more generated JSONL files")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--merge", action="store_true", help="Assemble all completed vector parts")
    args = parser.parse_args()
    device = torch.device(args.device)
    root = args.run_dir
    torch.manual_seed(42)
    if args.stage == "traces":
        traces(root, device)
    elif args.stage == "transcoders":
        train_bank(root, device, args.layer)
    else:
        data = root / "data"
        inputs = args.input or [data / name for name in ("atomic.jsonl", "composition.jsonl", "validation.jsonl")]
        if not args.input:
            inputs.extend(sorted((data / "suites").glob("*.jsonl")))
        for path in inputs:
            vectors(root, path, device, workers=args.workers, rank=args.rank, merge=args.merge)


if __name__ == "__main__":
    main()
