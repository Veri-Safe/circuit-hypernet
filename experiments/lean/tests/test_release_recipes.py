"""Exercise local checkpoints and validation on generated fixtures only."""

import json

import pytest
import torch

from s5_lean_circuit.hypernet.runtime import load_s5_base_model, sha256_file
from s5_lean_circuit.train import (
    SOURCES, atomic_order, build_model, checkpoint_path, load_model,
    recipe, save_checkpoint, validation_data,
)


@pytest.mark.parametrize("method", list(SOURCES))
def test_atomic_recipe(method):
    cfg = recipe(method, "atomic")
    assert cfg["steps"] == cfg["adaptation"]["scheduler_steps"]
    assert cfg["validations"][-1] == cfg["steps"]
    assert cfg["params"]["generator_lr"] > 0 and 0 < cfg["params"]["gate_max"] <= 1
    assert not any("sha256" in k for k in cfg["params"])
    with pytest.raises(ValueError):
        recipe(method, "atomic", "T_and_or")


def test_atomic_epoch_rotates_repeats():
    first, second = (atomic_order(13, 4, 42, i) for i in range(2))
    assert torch.equal(first[:13].sort().values, torch.arange(13))
    assert first[13:].tolist() == [0, 1, 2]
    assert second[13:].tolist() == [3, 4, 5]


def test_validation_excludes_held_out_and_aligns_sidecar(tmp_path):
    from s5_lean_circuit.circuit.prepare import atomic_save
    from s5_lean_circuit.generate import digest
    from s5_lean_circuit.hypernet.hidden397 import projection_inputs

    data = tmp_path / "data"
    data.mkdir()
    path = checkpoint_path(tmp_path, "Base", "base")
    path.parent.mkdir(parents=True)
    path.write_bytes(b"synthetic model")
    for name in ("tokenizer.model", "atomic.jsonl", "atomic.vectors.pt", "hidden_projection.pt"):
        (data / name).write_text(name, encoding="utf-8")
    atomic_save(data / "hidden_projection.json",
                dict(inputs=projection_inputs(tmp_path), projection=digest(data / "hidden_projection.pt")))
    cfg = recipe("Hidden", "composition", "T_or_and")
    cfg["mixed"]["validation_per_seen_family"] = 1
    tasks = cfg["adaptation"]["atomic_families"] + cfg["adaptation"]["composition_families"]
    (data / "validation.jsonl").write_text(
        "".join(json.dumps({"task": t}) + "\n" for t in tasks), encoding="utf-8")
    tensor = torch.arange(len(tasks), dtype=torch.float32)[:, None].expand(-1, 397)
    def save_features(value):
        path = data / "validation.hidden.pt"
        torch.save(value, path)
        atomic_save(data / "validation.hidden.json",
                    dict(rows=digest(data / "validation.jsonl"), features=digest(path),
                         projection=digest(data / "hidden_projection.pt")))

    save_features(tensor)
    rows, side = validation_data(data, cfg)
    assert [r["task"] for r in rows] == [tasks[i] for i in (4, 6, 7, 8)]
    assert side[:, 0].tolist() == [4, 6, 7, 8]
    save_features(tensor[:4])
    with pytest.raises(ValueError, match="row-aligned"):
        validation_data(data, cfg)


def test_local_checkpoint_round_trip_and_wrong_identity(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "tokenizer.model").write_bytes(b"synthetic fixture")
    cfg = recipe("Base", "base", smoke=True)
    cfg["tokenizer_sha256"] = sha256_file(data / "tokenizer.model")
    base = build_model(cfg["model"])
    path = checkpoint_path(tmp_path, "Base", "base")
    save_checkpoint(path, cfg, base, 1, 1.0)
    replica = load_model(tmp_path, "Base", "base", "", torch.device("cpu"))
    assert not replica.training
    for old, new in zip(base.parameters(), replica.parameters(), strict=True):
        torch.testing.assert_close(old, new)
    local = path.with_name("resolved_config.json")
    frozen, identity = load_s5_base_model(local, path, device=torch.device("cpu"), dtype=torch.float32)
    assert identity.step == 1 and not any(p.requires_grad for p in frozen.parameters())
    (data / "tokenizer.model").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Tokenizer"):
        load_model(tmp_path, "Base", "base", "", torch.device("cpu"))
    local.write_text(local.read_text().replace('"n_layer": 1', '"n_layer": 3'))
    with pytest.raises(ValueError, match="configuration"):
        load_s5_base_model(local, path, device=torch.device("cpu"))
