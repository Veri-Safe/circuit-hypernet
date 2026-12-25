"""Score independently trained Lean models on generated, paired test suites."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from .generate import digest, fixed_rows, suite_base
from .protocol import expected_first_tactic, extract_first_tactic
from .composition_loco_eval import _decode_hypernet_batch, _decode_model_batch, _derange_values
from .summarize import ATOMIC, COMPOSITIONS, CONTROLS, METHODS, SEEDS


@torch.inference_mode()
def score_rows(model, tokenizer, rows, vectors, *, method, device, gate=1., batch_size=16,
               circuit_present=True, base_fp32=False):
    """Decode equal-length prompts together and restore their original order."""
    if not rows or batch_size < 1:
        raise ValueError("Supply a non-empty set of rows and a positive batch size")
    base = method in ("Base", "Direct SFT")
    if not base and method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    if vectors is None:
        if method in ("C-HyperNet", "Hidden"):
            raise ValueError(f"{method} needs aligned features")
        if not base:
            vectors = torch.zeros(len(rows), 397)
    if vectors is not None and tuple(vectors.shape) != (len(rows), 397):
        raise ValueError("Expect one 397-dimensional vector per query")
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        ids = tokenizer.encode(row["query"])
        if not 0 < len(ids) < 128:
            raise ValueError(f"Invalid prompt length at row {i}")
        groups[len(ids)].append((i, ids))
    results = [None] * len(rows)
    training = model.training
    model.eval()
    opts = dict(device=torch.device(device), n_ctx=128, max_new_tokens=50)
    if base_fp32:
        if not base:
            raise ValueError("Full-precision Base decoding requires a Base model")
        opts["base_fp32"] = True
    try:
        for length in sorted(groups):
            entries = groups[length]
            for start in range(0, len(entries), batch_size):
                indices, prompts = zip(*entries[start:start + batch_size])
                if base:
                    texts = _decode_model_batch(model, tokenizer, prompts, **opts)
                else:
                    texts = _decode_hypernet_batch(
                        model, tokenizer, prompts, vectors[list(indices)], gate=gate,
                        circuit_present=circuit_present, **opts)
                for i, generated in zip(indices, texts, strict=True):
                    target = expected_first_tactic(rows[i]["response"])
                    answer = extract_first_tactic(generated)
                    results[i] = dict(task=rows[i]["task"], task_type=rows[i]["task"],
                                      seed=rows[i]["seed"], predicted_tactic=answer,
                                      expected_tactic=target, correct=answer == target)
    finally:
        model.train(training)
    return results


def read_suite(path, seed, number):
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if rows != fixed_rows(suite_base(seed, number)):
        raise ValueError(f"Unexpected questions, answers or order in {path}")
    return rows


def load_sidecar(path, method):
    if method not in ("C-HyperNet", "Hidden"):
        return None
    filename = path.with_suffix(".vectors.pt" if method == "C-HyperNet" else ".hidden.pt")
    vectors = torch.load(filename, map_location="cpu", weights_only=True, mmap=True)
    if vectors.shape != (4500, 397) or not torch.isfinite(vectors).all():
        raise ValueError(f"Check the feature file {filename}")
    if method == "C-HyperNet":
        from .circuit.prepare import verify_vectors
        verify_vectors(path, path.parents[2])
    else:
        from .hypernet.hidden397 import verify_hidden
        verify_hidden(path, path.parents[2])
    return vectors


def evaluate_suite(model, tokenizer, checkpoint, args, seed, number, tasks):
    path = args.run_dir / "data/suites" / f"{seed}_{number}.jsonl"
    rows = read_suite(path, seed, number)
    suite = dict(seed=str(seed), suite=str(number), bank_identity=digest(path))
    vectors = load_sidecar(path, args.method)
    donors = list(range(len(rows)))
    families = defaultdict(list)
    for i, row in enumerate(rows):
        families[row["task"]].append(i)
    if args.control == "within_family_swap":
        rng = random.Random(42)
        for family in sorted(families):
            indices = families[family]
            for i, donor in zip(indices, _derange_values(indices, rng), strict=True):
                donors[i] = donor
    for task in tasks:
        indices = families[task]
        output = {}
        # Keep paired strided partitions independent of process count.
        for part in (0, 1):
            selected = indices[part::2]
            subset = [rows[i] for i in selected]
            features = vectors[[donors[i] for i in selected]] if vectors is not None else None
            predictions = score_rows(model, tokenizer, subset, features, method=args.method,
                                     device=args.device, gate=checkpoint["gate"],
                                     circuit_present=args.control != "token_masked")
            for i, pred in zip(selected, predictions, strict=True):
                key = hashlib.sha256(rows[i]["query"].encode()).hexdigest()
                output[i] = dict(pred, canonical_global_index=i, target_event_key=key,
                                 source_index=donors[i] if vectors is not None else None)
        if len(output) != 500:
            raise ValueError(f"Incomplete task {task}")
        correct = sum(row["correct"] for row in output.values())
        result = dict(checkpoint=checkpoint, suite=suite, control=args.control, task=task,
                      predictions=[output[i] for i in indices], overall_total=500, overall_correct=correct)
        with (args.output / f"{seed}_{number}_{task}.json").open("x", encoding="utf-8") as f:
            json.dump(result, f, allow_nan=False, ensure_ascii=False)
        print(seed, number, task, correct, "/ 500", flush=True)


def main():
    from .train import checkpoint_path, load_model
    import sentencepiece as spm

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/lean"))
    parser.add_argument("--method", required=True, choices=("Base", "Direct SFT", *METHODS))
    parser.add_argument("--stage", choices=("atomic", "zero_shot", "composition"), required=True)
    parser.add_argument("--held-out", default="", choices=COMPOSITIONS)
    parser.add_argument("--control", default="matched", choices=("matched", *CONTROLS))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if (args.run_dir / "data/.smoke").exists():
        parser.error("Smoke fixtures cannot be evaluated as full runs")
    if args.stage == "composition":
        if not args.held_out or args.method == "Base":
            parser.error("Select a trained method and specify --held-out")
        tasks = ATOMIC + COMPOSITIONS
    else:
        if args.held_out or args.method == "Direct SFT":
            parser.error("Only composition folds use --held-out or Direct SFT")
        tasks = ATOMIC if args.stage == "atomic" else COMPOSITIONS
    if args.control != "matched":
        if args.method != "C-HyperNet" or not args.held_out:
            parser.error("Controls require a C-HyperNet composition fold")
        tasks = (args.held_out,)
    stage = "batch_shuffle" if args.control == "batch_shuffle" else args.stage
    train_stage = "base" if args.method == "Base" else ("atomic" if stage == "zero_shot" else stage)
    key = (args.run_dir, args.method, train_stage, args.held_out)
    path = checkpoint_path(*key)
    payload = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    checkpoint = dict(method=args.method, stage=stage, held_out=args.held_out,
                      checkpoint_sha256=digest(path), gate=float(payload.get("gate", 1.0)))
    del payload
    tokenizer = spm.SentencePieceProcessor(model_file=str(args.run_dir / "data/tokenizer.model"))
    model = load_model(*key, torch.device(args.device))
    args.output.mkdir(parents=True, exist_ok=False)
    for seed in SEEDS:
        for number in (1, 2):
            evaluate_suite(model, tokenizer, checkpoint, args, seed, number, tasks)


if __name__ == "__main__":
    main()
