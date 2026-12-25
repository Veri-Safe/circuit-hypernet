"""Check the complete release workflow without allocating a production model."""

import json
from pathlib import Path

from experiments.lean import reproduce
from experiments.lean.evaluation.summarize import COMPOSITIONS, METHODS, CONTROLS, SEEDS
from experiments.run import read_layout


def test_plan_resolves_every_dependency(tmp_path):
    layout = read_layout()
    assert len(layout) == len(set(layout.values()))
    assert all((reproduce.ROOT / source).is_file() for source in layout)
    outputs, trained = set(), set()
    for stage in reproduce.STAGES:
        for cmd in reproduce.commands(stage, tmp_path, None):
            assert "experiments/lean/" + cmd[0] in layout
            if cmd[0] not in (reproduce.TRAIN, reproduce.EVALUATE):
                continue
            args = dict(zip(cmd[1::2], cmd[2::2], strict=True))
            method = args["--method"]
            mode = args["--stage"]
            fold = args.get("--held-out", "")
            if cmd[0] == reproduce.TRAIN:
                if method != "Base":
                    assert ("Base", "base", "") in trained
                if fold and method != "Direct SFT":
                    assert (method, "atomic", "") in trained
                assert (method, mode, fold) not in trained
                trained.add((method, mode, fold))
            else:
                required = "base" if method == "Base" else mode
                if required == "zero_shot":
                    required = "atomic"
                if args["--control"] == "batch_shuffle":
                    required = "batch_shuffle"
                assert (method, required, fold) in trained
                assert args["--output"] not in outputs
                outputs.add(args["--output"])
    assert len(trained) == len(METHODS) + 1 + len(COMPOSITIONS) * (len(METHODS) + 2)
    assert len(outputs) == 2 * (len(METHODS) + 1) + len(COMPOSITIONS) * (len(METHODS) + 1 + len(CONTROLS))


def test_settings_match_the_evaluator():
    settings = json.loads((Path(__file__).parent / "lean/training/settings.json").read_bytes())
    assert tuple(map(str, settings["evaluation"]["seeds"])) == SEEDS
    assert tuple(settings["adaptation"]["composition_families"]) == COMPOSITIONS
    assert settings["evaluation"]["suites_per_seed"] == 2
    assert settings["evaluation"]["examples_per_family_per_suite"] == 500
