"""Regression tests for the public layout and the original scripts' working directory."""

import os

import pytest
import yaml

from experiments import run


@pytest.fixture
def release(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    scripts = root / "experiments" / "lean"
    scripts.mkdir(parents=True)
    (root / "experiments" / "paths.tsv").write_text(
        "original_path\trelease_path\n"
        "original/scripts/entry.py\texperiments/lean/entry.py\n"
        "original/config.txt\texperiments/lean/settings.txt\n",
        encoding="utf-8",
    )
    (scripts / "entry.py").write_text(
        "from pathlib import Path\n"
        "import sys\n"
        "assert Path(__file__).resolve() == Path.cwd() / 'original/scripts/entry.py'\n"
        "assert Path(sys.argv[1]).read_text() == 'setting'\n"
        "sys.exit(17)\n",
        encoding="utf-8",
    )
    (scripts / "settings.txt").write_text("setting", encoding="utf-8")
    monkeypatch.setattr(run, "ROOT", root)
    monkeypatch.setattr(run, "DEFAULT_WORKSPACE", root / ".circuit-workspace")
    return scripts, tmp_path / "workspace"


def test_script_uses_original_paths_and_propagates_exit_code(release):
    _, workspace = release
    result = run.main(["--workspace", os.fspath(workspace), "experiments/lean/entry.py",
                       "experiments/lean/settings.txt"])
    assert result == 17


def test_script_preserves_results_and_diagnostic_types(release, capfd):
    scripts, workspace = release
    (scripts / "entry.py").write_text(
        "import sys\n"
        "print('result=42')\n"
        "print('invalid input at row 9', file=sys.stderr)\n"
        "print('OutOfMemoryError: private context', file=sys.stderr)\n"
        "print('host: private context', file=sys.stderr)\n"
        "sys.exit(13)\n", encoding="utf-8")
    result = run.main(["--workspace", str(workspace), "experiments/lean/entry.py"])
    output = capfd.readouterr()
    assert result == 13 and output.out.strip() == "result=42"
    assert "invalid input at row 9" in output.err and "OutOfMemoryError" in output.err
    assert "private context" not in output.err


def test_atomic_entry_point_supports_package_imports(release):
    scripts, workspace = release
    with (run.ROOT / "experiments/paths.tsv").open("a", encoding="utf-8") as layout:
        for file in ("formal_training.py", "config.py"):
            layout.write(f"s5_lean_circuit/src/s5_lean_circuit/hypernet/{file}\texperiments/lean/{file}\n")
    (scripts / "config.py").write_text("code = 19\n", encoding="utf-8")
    (scripts / "formal_training.py").write_text(
        "from .config import code\nimport sys\n"
        "assert sys.argv[1:] == ['--config', 'original/config.txt']\n"
        "sys.exit(code)\n", encoding="utf-8")
    assert run.main(["--workspace", str(workspace), "experiments/lean/formal_training.py",
                     "--config", "experiments/lean/settings.txt"]) == 19


def test_refresh_keeps_local_edits_and_unmapped_assets(release):
    scripts, workspace = release
    run.prepare_workspace(workspace)
    user_asset = workspace / "model.txt"
    user_asset.write_text("restored model", encoding="utf-8")
    (scripts / "settings.txt").write_text("new release", encoding="utf-8")
    copy = workspace / "original/config.txt"
    run.prepare_workspace(workspace)
    assert copy.read_text() == "new release"
    copy.write_text("local edit", encoding="utf-8")
    with pytest.raises(ValueError, match="edited"):
        run.prepare_workspace(workspace)
    assert copy.read_text() == "local edit"
    assert user_asset.read_text() == "restored model"


def test_circuit_profile_binds_only_relative_paths_to_the_workspace(tmp_path):
    checkpoint = str(tmp_path / "my checkpoint")
    source = {
        "base": {"hf_checkpoint": checkpoint, "tokenizer": "${TOKENIZER_DIR}"},
        "stage_a": {"profile": "s3_circuit/configs/stage-a.yaml"},
        "data": {"train_path": "custom banks/train", "seed": 24},
        "model": {"output_root": "outputs/run", "num_layers": 36},
    }
    result = yaml.safe_load(run._circuit_profile(yaml.safe_dump(source).encode()))
    assert result == {
        "base": source["base"],
        "stage_a": {"profile": "${HC_ROOT}/s3_circuit/configs/stage-a.yaml"},
        "data": {"train_path": "${HC_ROOT}/custom banks/train", "seed": 24},
        "model": {"output_root": "${HC_ROOT}/outputs/run", "num_layers": 36},
    }
