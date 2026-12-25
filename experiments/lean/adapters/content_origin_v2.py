"""Deterministic donor permutations independent of model RNG."""

import torch


def derangement(size, *, seed, epoch=0):
    """One deterministic random N-cycle; local generator never changes model RNG."""
    if size < 2: raise ValueError('Need at least two examples')
    g = torch.Generator(device='cpu').manual_seed(int(seed) + int(epoch) * 1000003)
    order = torch.randperm(size, generator=g)
    sources = torch.empty(size, dtype=torch.long)
    sources[order] = order.roll(-1)
    if bool((sources == torch.arange(size)).any()) or torch.unique(sources).numel() != size:
        raise ValueError('Not a one-to-one derangement')
    return sources


def repair_same_query_donors(sources, query_ids, query_lengths):
    """Deterministically enforce different prompt donors using token IDs only.

    Preserve bijection; never inspect task labels, correctness or model output.
    No random redraws: scan recipients and swap with the first legal recipient.
    """
    result = sources.clone(); size = len(result)
    def same(a, b):
        return bool(query_lengths[a] == query_lengths[b]) and torch.equal(query_ids[a], query_ids[b])
    duplicate = []
    for first in range(0, size, 50000):
        ix = torch.arange(first, min(first+50000, size)); donor = result[ix]
        equal = (query_ids[ix] == query_ids[donor]).all(1) & (query_lengths[ix] == query_lengths[donor])
        duplicate.extend(ix[equal].tolist())
    swaps = 0
    for i in duplicate:
        if not same(i, int(result[i])): continue
        for offset in range(1, size):
            j = (i + offset) % size; di, dj = int(result[i]), int(result[j])
            if di != j and dj != i and not same(i, dj) and not same(j, di):
                result[i], result[j] = dj, di; swaps += 1; break
        else: raise ValueError('No legal different-query donor swap exists')
    if bool((result == torch.arange(size)).any()) or torch.unique(result).numel() != size:
        raise ValueError('Donor repair broke bijection or introduced a self pair')
    return result, {'initial_same_query_donor_count': len(duplicate), 'deterministic_donor_swaps': swaps,
        'final_same_query_donor_count': 0, 'repair_uses': 'recipient_and_donor_prompt_token_ids_only'}
