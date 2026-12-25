"""Prepare a local workspace and run a released experiment."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WORKSPACE = ROOT / ".circuit-workspace"
TEST_TARGETS = (
    "s4_circuit/tests",
    "s5_lean_circuit/tests",
)


def read_layout() -> dict[str, str]:
    with (ROOT / "experiments" / "paths.tsv").open(encoding="utf-8", newline="") as f:
        rows = csv.DictReader(f, delimiter="\t")
        return {row["release_path"]: row["original_path"] for row in rows}


def _destination(workspace: Path, name: str) -> Path:
    relative = Path(name)
    if relative.anchor or ".." in relative.parts or not relative.parts:
        raise ValueError(f"Invalid workspace path: {name}")
    target = workspace / relative
    if target.resolve() != target:
        raise ValueError(f"A mapped workspace path follows a link: {target}")
    return target


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp:
            tmp.write(data)
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _circuit_profile(data: bytes) -> bytes:
    """Keep the original loaders and their checkpoint configuration hashes compatible."""
    import yaml

    profile = yaml.safe_load(data)
    path_fields = {
        "base": ("hf_checkpoint", "tokenizer"),
        "stage_a": ("profile", "production_lr_policy", "canonical_export_manifest"),
        "data": ("manifest_path", "train_path", "validation_path"),
        "traces": ("train_root", "validation_root"),
        "model": ("public_transcoder_root", "native_model", "output_root"),
        "artifacts": ("output_root",),
    }
    for section, keys in path_fields.items():
        fields = profile.get(section, {})
        for key in keys:
            path = fields.get(key)
            if path and not Path(path).is_absolute() and not path.startswith("$"):
                fields[key] = "${HC_ROOT}/" + path
    return yaml.safe_dump(profile, sort_keys=False).encode("utf-8")


def prepare_workspace(workspace: Path | None = None) -> Path:
    """Prepare only mapped release files. Leave user-supplied banks and runs in place."""
    from filelock import FileLock

    workspace = (workspace or DEFAULT_WORKSPACE).expanduser().resolve()
    if ROOT.is_relative_to(workspace) or (workspace.is_relative_to(ROOT) and workspace != DEFAULT_WORKSPACE):
        raise ValueError(f"Use {DEFAULT_WORKSPACE} or a workspace outside the checkout.")
    workspace.mkdir(parents=True, exist_ok=True)
    receipt = _destination(workspace, ".circuit-layout.json")
    lock = _destination(workspace, ".circuit-layout.lock")
    with FileLock(str(lock)):
        owned = json.loads(receipt.read_bytes()) if receipt.exists() else {}
        current: dict[str, str] = {}
        pending = {}
        for released, original in read_layout().items():
            src = ROOT / released
            if not src.resolve().is_relative_to(ROOT):
                raise ValueError(f"Release path outside checkout: {released}")
            dst = _destination(workspace, original)
            data = src.read_bytes()
            if src.parent == ROOT / "experiments/arc_agi_1/circuits/configs" and src.suffix == ".yaml":
                data = _circuit_profile(data)
            current[original] = digest = hashlib.sha256(data).hexdigest()
            if dst.exists():
                if original not in owned:
                    raise FileExistsError(f"Existing user file at {dst}. Use a separate workspace.")
                old = hashlib.sha256(dst.read_bytes()).hexdigest()
                if old == digest:
                    continue
                if old != owned[original]:
                    raise ValueError(f"The workspace copy was edited: {dst}. Move it aside to refresh.")
            pending[original] = data

        removed = []
        for original in owned.keys() - current.keys():
            dst = _destination(workspace, original)
            if dst.exists():
                if hashlib.sha256(dst.read_bytes()).hexdigest() != owned[original]:
                    raise ValueError(f"Retired workspace file was edited: {dst}. Move it aside to continue.")
                removed.append(dst)

        # Claim new names before copying. An interrupted refresh can resume safely.
        before_copy = {**current, **owned}
        if before_copy != owned:
            _write(receipt, json.dumps(before_copy, sort_keys=True).encode())
        for original, data in pending.items():
            _write(workspace / original, data)
        for dst in removed:
            dst.unlink()
        if before_copy != current:
            _write(receipt, json.dumps(current, sort_keys=True).encode())
    return workspace


def _original_arg(arg: str, layout: dict[str, str]) -> str:
    option, sep, value = arg.partition("=") if arg.startswith("--") and "=" in arg else ("", "", arg)
    path = Path(value)
    if path.is_relative_to(ROOT):
        path = path.relative_to(ROOT)
    return option + sep + layout.get(path.as_posix(), value)


_MEMORY_ERROR = re.compile(rb"out\s*of\s*memory|(?:CUDA|CUBLAS|CUDNN)_?(?:ERROR|STATUS)_ALLOC_FAILED", re.I)
_DEVICE_DETAIL = re.compile(
    rb"\b(?:GPU|device)\s*[:#=]?\s*\d+\b|\b(?:device|gpu)[ _-]?(?:name|model|properties)\b"
    rb"|\b(?:host(?:name)?|local_world_size)\s*[:=]|\b(?:CUDA capability|compute capability)\b"
    rb"|\b\d+(?:\.\d+)?\s*(?:[KMGT]i?B|[KMGT]Bytes?)\b"
    rb"|\b(?:total|available|reserved|allocated|free)\s+(?:memory|capacity)\b",
    re.I,
)


def diagnostic_line(line: bytes) -> bytes:
    """Filter framework diagnostics without modifying result streams or exit codes."""
    if _MEMORY_ERROR.search(line):
        return b"OutOfMemoryError: allocation failed\n"
    if _DEVICE_DETAIL.search(line):
        return b"[device details omitted]\n"
    return line


def run_with_diagnostics(command, **kwargs) -> int:
    # Libraries and subprocesses may report device details outside the script's logger.
    with subprocess.Popen(command, stderr=subprocess.PIPE, **kwargs) as child:
        for line in child.stderr:
            message = diagnostic_line(line)
            if hasattr(sys.stderr, "buffer"):
                sys.stderr.buffer.write(message)
            else:
                sys.stderr.write(message.decode(errors="replace"))
            sys.stderr.flush()
        return child.wait()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--workspace", type=Path, help="work directory for generated data and models")
    parser.add_argument("--test", nargs=argparse.REMAINDER, metavar="PYTEST_ARG", help="run CPU tests")
    parser.add_argument("script", nargs="?", help="path to a released experiment script, relative to the checkout")
    parser.add_argument("arguments", nargs=argparse.REMAINDER, help="arguments to the script")
    args = parser.parse_args(argv)
    if not args.script and args.test is None:
        parser.error("supply an experiment script or --test")
    layout = read_layout()
    if args.script:
        script = _original_arg(args.script, layout)
        if script not in layout.values() or not script.endswith(".py"):
            parser.error(f"unknown experiment script: {args.script}")
        command = [script, *(_original_arg(arg, layout) for arg in args.arguments)]
    try:
        workspace = prepare_workspace(args.workspace)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    if args.test is not None:
        command = ["-m", "pytest", "-c", str(ROOT / "pytest.ini"), f"--rootdir={workspace}",
                   f"--confcutdir={workspace}", *TEST_TARGETS, *args.test]
    env = {**os.environ, "HC_ROOT": str(workspace)}
    # Package entry points need their parent package for relative imports.
    if args.script and script.startswith("s5_lean_circuit/"):
        env["PYTHONHASHSEED"] = "42"
    if args.script and script.startswith("s5_lean_circuit/src/"):
        module = Path(script).relative_to("s5_lean_circuit/src").with_suffix("")
        sources = [str(workspace / name / "src") for name in ("s5_lean_circuit", "s2_hypernet")]
        if env.get("PYTHONPATH"):
            sources.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(sources)
        command = ["-m", ".".join(module.parts), *command[1:]]
    elif args.script:
        sources = [str(workspace / name / "src") for name in
                   ("s1_lora_sft", "s2_hypernet", "s3_circuit", "s4_circuit")]
        if env.get("PYTHONPATH"):
            sources.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(sources)
    return run_with_diagnostics([sys.executable, *command], cwd=workspace, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
