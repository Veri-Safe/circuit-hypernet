"""Row-aligned Lean training and validation inputs made in the current run."""
from __future__ import annotations

import json

import torch


SIDECARS = {"C-HyperNet": "vectors", "Hidden": "hidden"}


def _sidecar(data_dir, stem, method, count):
    if method not in SIDECARS:
        return None
    path = data_dir / f"{stem}.{SIDECARS[method]}.pt"
    if method == "C-HyperNet":
        from s5_lean_circuit.circuit.prepare import verify_vectors
        verify_vectors(data_dir / f"{stem}.jsonl", data_dir.parent)
    elif method == "Hidden":
        from s5_lean_circuit.hypernet.hidden397 import verify_hidden
        verify_hidden(data_dir / f"{stem}.jsonl", data_dir.parent)
    side = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if not isinstance(side, torch.Tensor) or side.shape != (count, 397) or side.dtype != torch.float32:
        raise ValueError(f"Expected a row-aligned float32 [{count},397] tensor in {path}")
    return side


def validation_data(data_dir, config):
    shared = config["adaptation"]
    if config["held_out"]:
        families = [f for f in shared["composition_families"] if f != config["held_out"]]
        quota = config["mixed"]["validation_per_seen_family"]
    else:
        families = shared["atomic_families"]
        quota = config["atomic"]["validation_per_atomic_family"]
    counts = dict.fromkeys(families, 0)
    indices, rows = [], []
    count = 0
    with (data_dir / "validation.jsonl").open(encoding="utf-8") as handle:
        for count, line in enumerate(handle, start=1):
            row = json.loads(line)
            key = row["task"]
            if key in counts and counts[key] < quota:
                indices.append(count - 1)
                rows.append(row)
                counts[key] += 1
    if any(value != quota for value in counts.values()):
        raise ValueError(f"Insufficient validation examples for {families}")
    side = _sidecar(data_dir, "validation", config["method"], count)
    return rows, None if side is None else side[indices]


class TrainingRows:
    """Pack text once per invocation, keeping source indices aligned to the sidecar."""

    def __init__(self, data_dir, stem, config, tokenizer):
        families = config["adaptation"][stem + "_families"]
        path = data_dir / (stem + ".jsonl")
        with path.open("rb") as f:
            count = sum(1 for _ in f)
        ctx = config["adaptation"]["context_tokens"]
        # Compact storage on the host. Convert only the current batch to long.
        self.queries = torch.zeros((count, ctx), dtype=torch.int16)
        self.inputs = torch.zeros_like(self.queries)
        self.offsets = torch.zeros(count, dtype=torch.int16)
        self.side = _sidecar(data_dir, stem, config["method"], count)
        self.pools = {key: [] for key in families if key != config["held_out"]}
        with path.open(encoding="utf-8") as handle:
            for index, line in enumerate(handle):
                row = json.loads(line)
                task = row["task"]
                if task not in families:
                    raise ValueError(f"Unexpected task {task} in {path}")
                if task == config["held_out"]:
                    continue
                self.pools[task].append(index)
                query = row["query"]
                encoded = tokenizer.encode(query)
                # Offsets handle a subword that spans the prompt/response boundary.
                proto = tokenizer.encode_as_immutable_proto(query + row["response"])
                ids = [piece.id for piece in proto.pieces]
                start = next((i for i, piece in enumerate(proto.pieces) if piece.end > len(query)), len(ids))
                if not encoded or not 0 < start < len(ids) or max(len(ids), len(encoded)) > ctx:
                    raise ValueError(f"Invalid tokenized length or response boundary at {path}:{index+1}")
                self.queries[index, :len(encoded)] = torch.tensor(encoded)
                self.inputs[index, :len(ids)] = torch.tensor(ids)
                self.offsets[index] = start
        expected = (config["atomic"]["examples"] if stem == "atomic"
                    else config["mixed"]["composition_examples_per_fold"]) // len(self.pools)
        for task, pool in self.pools.items():
            if not pool or not config["smoke"] and len(pool) != expected:
                raise ValueError(f"Unexpected {task} count in {path}, got {len(pool)}")
        self.pools = {k: torch.tensor(v, dtype=torch.long) for k, v in self.pools.items()}

    def __len__(self):
        return len(self.queries)


def atomic_order(count, batch, seed, epoch):
    """Permute every example once, then add a rotating window for a full last batch."""
    generator = torch.Generator().manual_seed(seed + epoch * 1_000_003)
    repeats = (-count) % batch
    return torch.cat((torch.randperm(count, generator=generator),
                      (torch.arange(repeats) + epoch * repeats) % count))
