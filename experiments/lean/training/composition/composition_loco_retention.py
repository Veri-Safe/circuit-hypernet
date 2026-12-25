"""Deterministic mixed batches and response-only distillation for unseen families."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import torch
from torch import Tensor
from torch.nn import functional as F


@dataclass(frozen=True)
class RetentionExampleRef:
    """A source-qualified row reference used by the mixed sampler."""

    source: str
    task: str
    index: int

    def __post_init__(self) -> None:
        if self.source not in {"atomic", "composition"}:
            raise ValueError(f"unsupported retention source: {self.source}")
        if int(self.index) < 0:
            raise ValueError("retention row index must be non-negative")


def _check_task_pools(
    pools: Mapping[str, Tensor], expected_tasks: Sequence[str], name: str
) -> dict[str, Tensor]:
    expected = tuple(str(task) for task in expected_tasks)
    if tuple(pools) != expected:
        raise ValueError(f"{name} task order must be {expected}")
    result: dict[str, Tensor] = {}
    for task in expected:
        values = torch.as_tensor(pools[task], dtype=torch.long, device="cpu").reshape(-1)
        if values.numel() == 0:
            raise ValueError(f"{name} task pool is empty: {task}")
        if bool((values < 0).any()) or values.unique().numel() != values.numel():
            raise ValueError(f"{name} task pool contains invalid/duplicate indices: {task}")
        result[task] = values
    return result


class RetentionBatchSampler:
    """Restartable deterministic sampler with exact global task quotas.

    Each task owns a seeded permutation stream.  The row at a given global
    step is a pure function of ``(seed, task, step, quota)``; no mutable cursor
    or dataloader state is required. Construct one complete batch before
    shuffling student vectors or accumulating gradients over smaller slices.
    """

    def __init__(
        self,
        composition_pools: Mapping[str, Tensor],
        atomic_pools: Mapping[str, Tensor],
        *,
        seed: int,
        atomic_per_batch: int,
        composition_per_batch: int,
    ) -> None:
        self.composition_tasks = tuple(composition_pools)
        self.atomic_tasks = tuple(atomic_pools)
        self.batch_size = atomic_per_batch + composition_per_batch
        if len(self.composition_tasks) != 4 or len(self.atomic_tasks) != 4:
            raise ValueError("Expected four atomic and four seen composition families")
        if min(atomic_per_batch, composition_per_batch) <= 0 or atomic_per_batch % 4 or composition_per_batch % 4:
            raise ValueError("Each source must split evenly among four families")
        self.values = {"atomic_per_task": atomic_per_batch // 4, "composition_per_task": composition_per_batch // 4}
        self.seed = int(seed)
        self.world_size = 1
        self.composition_pools = _check_task_pools(
            composition_pools, self.composition_tasks, "composition"
        )
        self.atomic_pools = _check_task_pools(atomic_pools, self.atomic_tasks, "atomic")
        self._permutations: dict[tuple[str, str, int], Tensor] = {}

    def _permutation(self, source: str, task: str, epoch: int) -> Tensor:
        key = (source, task, int(epoch))
        if key not in self._permutations:
            pool = (
                self.atomic_pools[task]
                if source == "atomic"
                else self.composition_pools[task]
            )
            generator = torch.Generator(device="cpu")
            task_index = (
                self.atomic_tasks.index(task)
                if source == "atomic"
                else self.composition_tasks.index(task)
            )
            source_offset = 0 if source == "atomic" else 10_000_000
            generator.manual_seed(
                self.seed + source_offset + task_index * 1_000_003 + int(epoch) * 97_531
            )
            self._permutations[key] = pool[torch.randperm(pool.numel(), generator=generator)]
        return self._permutations[key]

    def _stream_slice(self, source: str, task: str, *, start: int, count: int) -> Tensor:
        pool = self.atomic_pools[task] if source == "atomic" else self.composition_pools[task]
        if int(count) <= 0:
            return torch.empty(0, dtype=torch.long)
        pieces: list[Tensor] = []
        cursor = int(start)
        remaining = int(count)
        while remaining:
            epoch, offset = divmod(cursor, int(pool.numel()))
            permutation = self._permutation(source, task, epoch)
            take = min(remaining, int(pool.numel()) - offset)
            pieces.append(permutation[offset : offset + take])
            cursor += take
            remaining -= take
        return torch.cat(pieces, dim=0)

    def _rank_refs(self, step: int, rank: int) -> list[RetentionExampleRef]:
        if int(step) < 0:
            raise ValueError("retention step must be non-negative")
        if not 0 <= int(rank) < self.world_size:
            raise ValueError("retention rank is outside world size")
        comp_each = int(self.values["composition_per_task"]) // self.world_size
        atomic_each = int(self.values["atomic_per_task"]) // self.world_size
        refs: list[RetentionExampleRef] = []
        for task in self.composition_tasks:
            total = int(self.values["composition_per_task"])
            start = int(step) * total + int(rank) * comp_each
            refs.extend(
                RetentionExampleRef("composition", task, int(index))
                for index in self._stream_slice(
                    "composition", task, start=start, count=comp_each
                ).tolist()
            )
        for task in self.atomic_tasks:
            total = int(self.values["atomic_per_task"])
            start = int(step) * total + int(rank) * atomic_each
            refs.extend(
                RetentionExampleRef("atomic", task, int(index))
                for index in self._stream_slice(
                    "atomic", task, start=start, count=atomic_each
                ).tolist()
            )
        return refs

    def local_batch(self, step: int, *, rank: int) -> tuple[RetentionExampleRef, ...]:
        refs = self._rank_refs(step, int(rank))
        expected = self.batch_size // self.world_size
        if len(refs) != expected:
            raise RuntimeError("retention rank-local batch cardinality changed")
        return tuple(refs)

    def global_batch(self, step: int) -> tuple[RetentionExampleRef, ...]:
        refs: list[RetentionExampleRef] = []
        for rank in range(self.world_size):
            refs.extend(self._rank_refs(step, rank))
        if len(refs) != self.batch_size:
            raise RuntimeError("retention global batch cardinality changed")
        return tuple(refs)


def atomic_response_token_mask(
    labels: Tensor,
    *,
    response_start: Tensor,
    input_lengths: Tensor,
    is_atomic: Tensor,
    special_token_ids: Iterable[int] = (),
) -> Tensor:
    """Return a mask over shifted logits for atomic response tokens only.

    ``labels[:, 1:]`` is the target for ``logits[:, :-1]``.  Therefore the
    absolute target position is ``1..sequence_length-1`` and the first valid
    response position is the stored, tokenizer-derived ``response_start``.
    """

    if labels.ndim != 2:
        raise ValueError("labels must be [batch, sequence]")
    batch, sequence = labels.shape
    response_start = torch.as_tensor(response_start, device=labels.device, dtype=torch.long).reshape(-1)
    input_lengths = torch.as_tensor(input_lengths, device=labels.device, dtype=torch.long).reshape(-1)
    is_atomic = torch.as_tensor(is_atomic, device=labels.device, dtype=torch.bool).reshape(-1)
    if response_start.numel() != batch or input_lengths.numel() != batch or is_atomic.numel() != batch:
        raise ValueError("response metadata does not align with labels")
    if bool(((response_start <= 0) | (response_start >= input_lengths)).any()):
        raise ValueError("response boundaries must leave prompt and response tokens")
    positions = torch.arange(1, sequence, device=labels.device, dtype=torch.long)[None, :]
    mask = (
        is_atomic[:, None]
        & (positions >= response_start[:, None])
        & (positions < input_lengths[:, None])
        & (labels[:, 1:] != -100)
    )
    special = tuple(int(value) for value in special_token_ids)
    if special:
        special_tensor = torch.tensor(special, device=labels.device, dtype=labels.dtype)
        mask &= ~torch.isin(labels[:, 1:], special_tensor)
    return mask


def atomic_kd_loss_sum(
    student_logits: Tensor,
    teacher_logits: Tensor,
    response_mask: Tensor,
    *,
    temperature: float = 2.0,
) -> tuple[Tensor, int]:
    """Return ``(sum, count)`` for ``KL(teacher || student)`` at temperature T."""

    if student_logits.shape != teacher_logits.shape:
        raise ValueError("teacher/student logits must have identical shapes")
    if student_logits.ndim != 3:
        raise ValueError("teacher/student logits must be [batch, sequence, vocab]")
    expected = (student_logits.shape[0], student_logits.shape[1] - 1)
    if tuple(response_mask.shape) != expected:
        raise ValueError(f"response_mask must have shape {expected}")
    if not float(temperature) > 0:
        raise ValueError("KD temperature must be positive")
    shifted_student = student_logits[:, :-1].float() / float(temperature)
    shifted_teacher = teacher_logits[:, :-1].float() / float(temperature)
    token_kl = F.kl_div(
        F.log_softmax(shifted_student, dim=-1),
        F.softmax(shifted_teacher, dim=-1),
        reduction="none",
    ).sum(dim=-1)
    mask = response_mask.to(device=token_kl.device, dtype=torch.bool)
    count = int(mask.sum().item())
    if count == 0:
        return token_kl.sum() * 0.0, 0
    return token_kl.masked_select(mask).sum() * (float(temperature) ** 2), count
