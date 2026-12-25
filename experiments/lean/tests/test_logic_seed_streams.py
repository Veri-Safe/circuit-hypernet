"""Regression checks for the name/branch shortcut. Uses only synthetic samples."""

from collections import Counter
from dataclasses import asdict
import random

import pytest

from s5_lean_circuit.logic_tasks import (
    LEGACY_SEED_PROTOCOL, SEED_PROTOCOL, TrulyRandomDatasetGenerator, stream_seed,
)
from s5_lean_circuit.protocol import (
    ATOMIC_TASKS, STAGE_B_RENDERER_VERSION, STAGE_B_RENDERER_VERSION_V1,
    generate_sample, stage1_task_for_sample,
)


def _spelling(name):
    if name[-1].isdigit():
        return "digits"
    return "single" if len(name) == 1 else "letters"


def _check_branch_counts(counts, branches):
    # Check each spelling separately. An aggregate can hide opposing correlations.
    for spelling in ("digits", "letters", "single"):
        total = sum(counts[spelling, b] for b in range(branches))
        assert total > 200
        for b in range(branches):
            assert abs(counts[spelling, b] / total - 1 / branches) < 0.09, counts


@pytest.mark.parametrize("task", ["T_and_or", "T_or_and", "T_and_or_and", "T_nested_or"])
def test_first_name_does_not_reveal_proof_branch(task):
    counts = Counter()
    for seed in range(1536):
        sample = TrulyRandomDatasetGenerator(seed).generate_sample(task)
        if task == "T_nested_or":
            branch = sample.props.index(sample.premises[0][1])
        else:
            branch = int("Or.inr" in sample.tactic)
        counts[_spelling(sample.props[0]), branch] += 1
    _check_branch_counts(counts, 3 if task == "T_nested_or" else 2)


def test_atomic_task_schedule_is_unchanged_and_separate_from_names():
    counts = Counter()
    for seed in range(4096):
        task = stage1_task_for_sample(
            sample_seed=seed, global_sample_index=seed, total_samples=4096,
            schedule_type="atomic_only",
        )
        assert task == random.Random(seed).choice(ATOMIC_TASKS)
        if task in ("S_or_l", "S_or_r"):
            sample = TrulyRandomDatasetGenerator(seed).generate_sample(task)
            counts[_spelling(sample.props[0]), int(task == "S_or_r")] += 1
    _check_branch_counts(counts, 2)


def test_independent_draws_and_repeatable_rendering():
    assert SEED_PROTOCOL == "split-v2"
    before = random.getstate()
    for seed in range(32):
        seeds = {stream_seed(seed, k) for k in ("branch", "names", "surface", "premises")}
        assert len(seeds | {seed}) == 5
        auto = TrulyRandomDatasetGenerator(seed).generate_sample()
        assert auto == TrulyRandomDatasetGenerator(seed).generate_sample(auto.task_type)
        generator = TrulyRandomDatasetGenerator(seed)
        generator.name_gen.random_var_name()
        renamed = generator.generate_sample("T_nested_or")
        original = TrulyRandomDatasetGenerator(seed).generate_sample("T_nested_or")
        assert renamed.props.index(renamed.premises[0][1]) == original.props.index(original.premises[0][1])
        assert "render_seed" not in asdict(original)
        expected = original.to_input_output()
        assert expected == original.to_input_output(premise_order_seed=seed)
        assert expected == generate_sample("T_nested_or", seed, renderer_version=STAGE_B_RENDERER_VERSION)
        for family in ("narrow", "broad_medium", "broad_full"):
            assert generate_sample("T_or_and", seed, surface_family=family) == generate_sample(
                "T_or_and", seed, surface_family=family,
            )
    assert random.getstate() == before


def test_legacy_replay_is_explicit_and_preserves_the_released_sample():
    # The insertion-order renderer gives a hash-seed-independent regression fixture.
    options = dict(renderer_version=STAGE_B_RENDERER_VERSION_V1)
    old = generate_sample("T_nested_or", 42, seed_protocol=LEGACY_SEED_PROTOCOL, **options)
    assert old[0].splitlines() == [
        "state_0:", "d gdc r f fqofp : Prop", "m : f", "h75 : r", "ht : fqofp", "⊢ (d ∨ gdc) ∨ r",
    ]
    assert old[1].splitlines()[1] == "exact Or.inr h75"
    assert generate_sample("T_nested_or", 42, **options) != old
    with pytest.raises(ValueError, match="seed protocol"):
        generate_sample("T_nested_or", 42, seed_protocol="typo")


def test_data_directory_rejects_legacy_or_mixed_seed_protocols(tmp_path):
    from s5_lean_circuit.generate import check_seed_protocol

    data = tmp_path / "data"
    data.mkdir()
    legacy = data / "validation.jsonl"
    legacy.touch()
    with pytest.raises(ValueError, match="fresh run directory"):
        check_seed_protocol(data, initialize=True)
    assert not (data / "seed_protocol.txt").exists()
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    check_seed_protocol(fresh, initialize=True)
    check_seed_protocol(fresh)
    check_seed_protocol(fresh, initialize=True)
    marker = fresh / "seed_protocol.txt"
    assert marker.read_text().strip() == SEED_PROTOCOL
    marker.write_text(LEGACY_SEED_PROTOCOL)
    with pytest.raises(ValueError, match="fresh run directory"):
        check_seed_protocol(fresh, initialize=True)
    assert marker.read_text() == LEGACY_SEED_PROTOCOL


def test_partial_training_iteration_does_not_change_global_rng():
    from s5_lean_circuit.generate import training_rows

    state = random.getstate()
    rows = training_rows("composition", 1)
    first = next(rows)
    assert random.getstate() == state
    assert first == next(training_rows("composition", 1))
