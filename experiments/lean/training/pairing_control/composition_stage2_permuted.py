"""Reassign student circuit inputs over a full training batch."""

import hashlib

import torch
from torch import Tensor


def query_fingerprints(query_ids: Tensor, query_mask: Tensor) -> Tensor:
    """Hash actual prompt tokens; padding, task labels and gold are excluded."""
    ids, mask = query_ids.detach().cpu().long(), query_mask.detach().cpu().bool()
    if ids.ndim != 2 or ids.shape != mask.shape or not bool(mask.any(1).all()):
        raise ValueError("invalid prompt tokens/mask for condition shuffle")
    hashes = [list(hashlib.sha256(row[valid].numpy().astype("<i8").tobytes()).digest())
              for row, valid in zip(ids, mask, strict=True)]
    return torch.tensor(hashes, dtype=torch.uint8)


def donor_permutation(fingerprints: Tensor, *, seed: int, step: int) -> tuple[Tensor, dict]:
    from .hypernet.content_origin_v2 import derangement, repair_same_query_donors

    if step < 0 or fingerprints.ndim != 2 or fingerprints.shape[1] != 32:
        raise ValueError("invalid step or prompt fingerprints")
    fingerprints = fingerprints.cpu()
    sources = derangement(len(fingerprints), seed=seed, epoch=step)
    sources, repair = repair_same_query_donors(
        sources, fingerprints, torch.full((len(fingerprints),), 32, dtype=torch.long)
    )
    if bool((fingerprints == fingerprints.index_select(0, sources)).all(1).any()):
        raise ValueError("condition shuffle retained an identical prompt donor")
    return sources, repair
