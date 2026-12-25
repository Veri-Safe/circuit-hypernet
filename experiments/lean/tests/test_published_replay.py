"""Check family balancing, replay masking and the batch-shuffle control."""

from collections import Counter

import pytest
import torch

from s5_lean_circuit.composition_loco_retention import (
    RetentionBatchSampler, atomic_kd_loss_sum, atomic_response_token_mask,
)
from s5_lean_circuit.composition_stage2_permuted import donor_permutation, query_fingerprints
from s5_lean_circuit.train import SOURCES, recipe


TASKS = ("T_and_or", "T_or_and", "T_and_or_and", "T_nested_and", "T_nested_or")


@pytest.mark.parametrize("task", TASKS)
def test_replay_recipes(task):
    for method in ("Direct SFT", *SOURCES):
        config = recipe(method, "composition", task)
        shared, mixed = config["adaptation"], config["mixed"]
        assert config["params"]["validation_total"] == 4 * mixed["validation_per_seen_family"]
        assert shared["global_batch_size"] == 512
        assert mixed["atomic_examples_per_batch"] == 128
        assert mixed["composition_examples_per_batch"] == 384
        assert config["validations"][-1] == config["steps"]
        if method == "C-HyperNet":
            shuffled = recipe(method, "batch_shuffle", task)
            assert config == dict(shuffled, stage="composition")
    pools = {t: torch.arange(110) for t in TASKS if t != task}
    atomic = {t: torch.arange(50) for t in shared["atomic_families"]}
    sampler = RetentionBatchSampler(pools, atomic, seed=42, atomic_per_batch=128,
                                    composition_per_batch=384)
    for step in (0, 1, 11999):
        refs = sampler.global_batch(step)
        assert refs == sampler.global_batch(step)
        assert Counter(r.task for r in refs) == {**dict.fromkeys(atomic, 32), **dict.fromkeys(pools, 96)}


def test_shuffle_keeps_all_rows_and_excludes_identical_prompts():
    config = recipe("C-HyperNet", "batch_shuffle", "T_and_or_and")
    size = config["adaptation"]["global_batch_size"]
    seed = config["mixed"]["batch_shuffle_control"]["permutation_seed"]
    prompts = torch.arange(size).view(-1, 1)
    prompts[0] = prompts[1]
    marks = query_fingerprints(prompts, torch.ones_like(prompts))
    for step in (0, config["steps"] - 1):
        donors, _ = donor_permutation(marks, seed=seed, step=step)
        assert torch.equal(torch.sort(donors).values, torch.arange(size))
        assert not (prompts[donors] == prompts).any()


def test_kd_is_confined_to_atomic_response_tokens():
    labels = torch.tensor([[5, 7, 9, 3, 0], [5, 7, 9, 3, 0]])
    mask = atomic_response_token_mask(labels, response_start=[2, 2], input_lengths=[4, 4],
                                      is_atomic=[True, False], special_token_ids=[0, 1, 2, 3])
    assert mask.nonzero().tolist() == [[0, 1]]
    logits = torch.zeros(2, 5, 10, requires_grad=True)
    loss, count = atomic_kd_loss_sum(logits, torch.randn_like(logits), mask)
    assert count == 1
    loss.backward()
    assert logits.grad.abs().sum(-1).nonzero().tolist() == [[0, 1]]
