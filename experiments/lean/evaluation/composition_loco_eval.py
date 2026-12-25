"""Exact-match decoding helpers for Lean."""
from contextlib import nullcontext
import random
from typing import Any, Sequence

import torch
from torch import Tensor


def _derange_values(values: list[int], rng: random.Random) -> list[int]:
    if len(values) < 2:
        raise ValueError("shuffled Circuit control requires at least two events")
    target_values = list(values)
    permutation = list(values)
    rng.shuffle(permutation)
    fixed = [offset for offset, source in enumerate(permutation) if target_values[offset] == source]
    if len(fixed) == 1:
        index = fixed[0]
        other = (index + 1) % len(values)
        permutation[index], permutation[other] = permutation[other], permutation[index]
    elif fixed:
        fixed_values = [permutation[index] for index in fixed]
        for offset, index in enumerate(fixed):
            permutation[index] = fixed_values[(offset + 1) % len(fixed_values)]
    if any(target_values[index] == source for index, source in enumerate(permutation)):
        raise RuntimeError("Circuit shuffle produced a fixed point")
    if sorted(permutation) != sorted(target_values):
        raise RuntimeError("Circuit shuffle is not a permutation")
    return permutation

def _autocast(device: torch.device):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


@torch.inference_mode()
def _decode_model_batch(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt_ids_batch: Sequence[Sequence[int]],
    *,
    device: torch.device,
    n_ctx: int,
    max_new_tokens: int,
    base_fp32: bool = False,
) -> list[str]:
    """Greedily decode equal-length prompts as one model batch.

    The S5 GPT forward path has no padding attention mask.  Callers therefore
    group prompts by their exact canonical length before entering this helper;
    every row remains aligned at every generation step.
    """

    if not prompt_ids_batch:
        return []
    lengths = {len(prompt) for prompt in prompt_ids_batch}
    if len(lengths) != 1:
        raise ValueError("batched composition decoding requires equal prompt lengths")
    values = torch.tensor(list(prompt_ids_batch), dtype=torch.long, device=device)
    start = int(values.shape[1])
    generated: list[list[int]] = [[] for _ in prompt_ids_batch]
    finished = torch.zeros((values.shape[0],), dtype=torch.bool, device=device)
    max_steps = min(int(max_new_tokens), max(0, int(n_ctx) - start))
    for _ in range(max_steps):
        with nullcontext() if base_fp32 else _autocast(device):
            output = model(values)
            logits = output[0] if isinstance(output, (tuple, list)) else getattr(output, "logits", output)
            predicted = logits[:, -1, :].argmax(dim=-1)
        active = ~finished
        for row in range(values.shape[0]):
            if bool(active[row].item()):
                token = int(predicted[row].item())
                generated[row].append(token)
            else:
                token = int(values[row, -1].item())
            predicted[row] = token
        values = torch.cat((values, predicted.unsqueeze(1)), dim=1)
        for row in range(values.shape[0]):
            if bool(active[row].item()):
                decoded = tokenizer.decode(values[row].tolist())
                if "proof complete" in decoded or "no goals" in decoded:
                    finished[row] = True
        if bool(finished.all().item()):
            break
    return [tokenizer.decode(tokens) for tokens in generated]


@torch.inference_mode()
def _decode_hypernet_batch(
    core: Any,
    tokenizer: Any,
    prompt_ids_batch: Sequence[Sequence[int]],
    vectors: Tensor,
    *,
    device: torch.device,
    n_ctx: int,
    max_new_tokens: int,
    circuit_present: bool = True,
    gate: float = 1.0,
) -> list[str]:
    """Generate one LoRA per row and decode the rows in one forward batch."""

    if not prompt_ids_batch:
        return []
    lengths = {len(prompt) for prompt in prompt_ids_batch}
    if len(lengths) != 1:
        raise ValueError("batched HyperNet decoding requires equal prompt lengths")
    if vectors.ndim != 2 or vectors.shape[0] != len(prompt_ids_batch):
        raise ValueError("batched HyperNet vectors must align with prompt rows")
    values = torch.tensor(list(prompt_ids_batch), dtype=torch.long, device=device)
    query_ids = values.clone()
    query_mask = torch.ones_like(query_ids, dtype=torch.bool)
    present = torch.full(
        (values.shape[0],), bool(circuit_present), dtype=torch.bool, device=device
    )
    with _autocast(device):
        state = core.generate_lora(
            query_ids,
            query_mask,
            vectors.to(device=device),
            circuit_present=present,
            gate_multiplier=float(gate),
        )
    start = int(values.shape[1])
    generated: list[list[int]] = [[] for _ in prompt_ids_batch]
    finished = torch.zeros((values.shape[0],), dtype=torch.bool, device=device)
    max_steps = min(int(max_new_tokens), max(0, int(n_ctx) - start))
    with core.controller.activate(state):
        for _ in range(max_steps):
            with _autocast(device):
                logits = core.base_logits(values)
                predicted = logits[:, -1, :].argmax(dim=-1)
            active = ~finished
            for row in range(values.shape[0]):
                if bool(active[row].item()):
                    token = int(predicted[row].item())
                    generated[row].append(token)
                else:
                    token = int(values[row, -1].item())
                predicted[row] = token
            values = torch.cat((values, predicted.unsqueeze(1)), dim=1)
            for row in range(values.shape[0]):
                if bool(active[row].item()):
                    decoded = tokenizer.decode(values[row].tolist())
                    if "proof complete" in decoded or "no goals" in decoded:
                        finished[row] = True
            if bool(finished.all().item()):
                break
    return [tokenizer.decode(tokens) for tokens in generated]
