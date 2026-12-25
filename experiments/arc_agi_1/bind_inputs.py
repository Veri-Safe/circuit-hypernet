"""Bind the current run to the user's own exported REARC8 model and tokenizer."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

MODEL = Path("outputs/nvarc/qwen3_4b_sft/rearc_scale_coord/rearc_scale/hf/r8_s42/step_130-hf")
TOKENIZER = Path("base_models/qwen/Qwen3-4B-Thinking-2507-16t")
IDENTITY = Path("outputs/arc_base.json")


def sha256(path: Path) -> str:
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Missing or empty artifact: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_identity(workspace: Path) -> dict:
    base = workspace / MODEL
    tokenizer = workspace / TOKENIZER
    config = json.loads((base / "config.json").read_text(encoding="utf-8"))
    if (config.get("num_hidden_layers"), config.get("hidden_size")) != (36, 2560):
        raise ValueError("Expected the Qwen3-4B architecture")
    index = "model.safetensors.index.json"
    weights = json.loads((base / index).read_text(encoding="utf-8")).get("weight_map")
    if not isinstance(weights, dict) or not weights:
        raise ValueError("Missing safetensors weight map")
    shards = set(weights.values())
    if any(not isinstance(name, str) or any(c in name for c in "/\\:")
           or not name.endswith(".safetensors") for name in shards):
        raise ValueError("Invalid shard filename")
    if shards != {p.name for p in base.glob("*.safetensors")}:
        raise ValueError("Model shard files do not match the index")
    files = {name: {"sha256": sha256(base / name), "size_bytes": (base / name).stat().st_size}
             for name in sorted(shards | {"config.json", index})}
    encoded = json.dumps({"files": files}, sort_keys=True, separators=(",", ":")).encode()
    return {
        "expected_files": {name: entry["sha256"] for name, entry in files.items()},
        "aggregate_sha256": hashlib.sha256(encoded).hexdigest(),
        "tokenizer_config_sha256": sha256(tokenizer / "tokenizer_config.json"),
        "token_mapping_sha256": sha256(tokenizer / "nvarc_16t_token_mapping.json"),
    }


def bind(workspace: Path) -> dict:
    identity = build_identity(workspace)
    path = workspace / IDENTITY
    if path.exists():
        if identity != json.loads(path.read_text(encoding="utf-8")):
            raise ValueError("Base identity changed. Start a new workspace for a different model.")
    else:
        with path.open("x", encoding="utf-8") as output:
            json.dump(identity, output, indent=2, sort_keys=True)
    return identity


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    print(bind(parser.parse_args().workspace)["aggregate_sha256"])
