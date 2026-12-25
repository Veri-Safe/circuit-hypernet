"""Prepare signed Hidden inputs from the frozen Base's own first answers."""

import argparse
import heapq
import itertools
import json
from pathlib import Path
import sys

if sys.platform == "win32":
    import numpy
import torch
from sentencepiece import SentencePieceProcessor

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / name / "src") for name in ("s5_lean_circuit", "s2_hypernet")]

from s5_lean_circuit.circuit.traces import greedy_full_output_traces_from_prompts_batched
from s5_lean_circuit.hypernet.hidden397 import apply_projection, extract_hidden_summary, fit_projection
from s5_lean_circuit.train import load_model

TASKS = ("S_and", "S_or_l", "S_or_r", "S_id")


def prompts(path, tokenizer):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            yield row["task"], int(row["seed"]), tokenizer.encode(row["query"])


def batched(items, size):
    it = iter(items)
    while batch := list(itertools.islice(it, size)):
        yield batch


def training_sample(traces, per_family=4096):
    """Keep the earliest event keys of each family, independently of file order."""
    heaps = {task: [] for task in TASKS}
    for i, trace in enumerate(traces):
        heap = heaps[trace.task_type]
        item = (-int(trace.event_key, 16), i, trace)
        if len(heap) < per_family:
            heapq.heappush(heap, item)
        elif item[0] > heap[0][0]:
            heapq.heapreplace(heap, item)
    if any(len(h) != per_family for h in heaps.values()):
        raise ValueError("Insufficient atomic training rows for the published PCA")
    return [(i, trace) for h in heaps.values() for _, i, trace in sorted(h, reverse=True)]


@torch.inference_mode()
def prepare(run_dir, device, batch_size, files):
    from s5_lean_circuit.circuit.prepare import atomic_save
    from s5_lean_circuit.generate import digest
    from s5_lean_circuit.hypernet.hidden397 import projection_inputs, verify_projection

    data = run_dir / "data"
    tokenizer = SentencePieceProcessor(model_file=str(data / "tokenizer.model"))
    model = load_model(run_dir, "Base", "base", "", device).eval()

    def batches(path):
        for batch in batched(prompts(path, tokenizer), batch_size):
            yield greedy_full_output_traces_from_prompts_batched(
                model, tokenizer, requests=batch, device=device, batch_size=batch_size)

    def summary(batch):
        return extract_hidden_summary(model, batch)[0]

    projection_path = data / "hidden_projection.pt"
    if projection_path.exists():
        verify_projection(run_dir)
        projection = torch.load(projection_path, map_location=device, weights_only=True)
    else:
        from s5_lean_circuit.circuit.prepare import verify_vectors
        atomic = data / "atomic.jsonl"
        verify_vectors(atomic, run_dir)
        vectors = torch.load(atomic.with_suffix(".vectors.pt"), map_location="cpu",
                             weights_only=True, mmap=True)
        selected = training_sample(itertools.chain.from_iterable(batches(atomic)))
        indices, traces = zip(*selected)
        selected_vectors = vectors[list(indices)].to(device)
        raw = torch.cat([summary(batch) for batch in batched(traces, batch_size)])
        projection, _ = fit_projection(raw, selected_vectors)
        atomic_save(projection_path, {k: v.cpu() for k, v in projection.items()})
        atomic_save(projection_path.with_suffix(".json"),
                    dict(inputs=projection_inputs(run_dir), projection=digest(projection_path)))
        del raw, vectors
    for path in files:
        if path.suffix != ".jsonl":
            raise ValueError("Expected a JSONL input")
        rows_sha = digest(path)
        with path.open("rb") as stream:
            count = sum(1 for _ in stream)
        values = torch.empty(count, 397)
        cursor = 0
        for batch in batches(path):
            features = apply_projection(summary(batch), projection).cpu()
            if features.shape != (len(batch), 397) or not torch.isfinite(features).all():
                raise ValueError("Invalid Hidden projection")
            values[cursor:cursor + len(batch)] = features
            cursor += len(batch)
        if not cursor or cursor != count or rows_sha != digest(path):
            raise ValueError(f"Incomplete or changed input {path}")
        target = path.with_suffix(".hidden.pt")
        atomic_save(target, values)
        atomic_save(path.with_suffix(".hidden.json"),
                    dict(rows=rows_sha, features=digest(target), projection=digest(projection_path)))
        print(f"{target} ({len(values)} rows)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/lean"))
    parser.add_argument("--input", type=Path, action="append")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Use a positive batch size")
    data = args.run_dir / "data"
    files = args.input or ([data / name for name in ("atomic.jsonl", "composition.jsonl", "validation.jsonl")]
                           + sorted((data / "suites").glob("*.jsonl")))
    prepare(args.run_dir, torch.device(args.device), args.batch_size, files)
