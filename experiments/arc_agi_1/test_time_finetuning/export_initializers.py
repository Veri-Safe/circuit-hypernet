"""Export the first canonical rank-16 update per task using a trained generator."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_base_step130_ttft_lr2e5_job as ttft


def export(args):
    import torch
    from s2_hypernet.nvarc_pg.runtime import DistributedContext
    from s2_hypernet.nvarc_pg.eval_manifest import query_manifest_sha256
    from s4_circuit.artifacts import load_vector_bank
    from s4_circuit.batches import validate_logical_batch_manifest
    from s4_circuit.config import load_config
    from s4_circuit.contracts import semantic_sha256
    from s4_circuit.evaluation import _checkpoint_identity, _generate_lora
    from s4_circuit.join import load_eval_join_bundle, load_join_bundle
    from s4_circuit.runtime import build_evaluation_system
    from s4_circuit.ttft.data import build_support_rows, rows_identity
    from s2_hypernet.nvarc_pg.checkpoint import inspect_frozen_hf_checkpoint

    os.environ["HC_ROOT"] = str(ROOT)
    config = load_config(args.config)
    arm = {"query_only": "query_only", "f3_independent_attention": "circuit"}[config.variant_id]
    destination = ROOT / ttft.manifest_path(arm)
    if destination.exists():
        raise FileExistsError(f"Already exported: {destination}")
    s2 = config.load_s2_config()
    base = inspect_frozen_hf_checkpoint(hf_checkpoint=s2.base.hf_checkpoint,
                                       tokenizer=s2.base.tokenizer,
                                       source_run_manifest=s2.base.source_run_manifest,
                                       profile=s2.profile, layout=s2.target_layout)
    if base["hf_aggregate_sha256"] != ttft.base_sha():
        raise ValueError("Wrong base model")
    train, train_meta = load_join_bundle(args.train_join)
    if len(train) != config.train_artifacts.expected_events:
        raise ValueError("Incomplete training join")
    validate_logical_batch_manifest(config.batch_manifest, config=config)
    fresh = json.loads((Path(config.fresh_init_root) / "manifest.json").read_text())
    identity = _checkpoint_identity(config=config, s2=s2, base_manifest_sha256=semantic_sha256(base),
                                    train_join_metadata=train_meta,
                                    fresh_init_sha256=fresh["aggregate_sha256"])
    state = json.loads((args.checkpoint / "trainer_state.json").read_text())
    if state["global_step"] != 300:
        raise ValueError("Expected a generator at step 300")
    challenges, views, _ = ttft.frozen_views(s2)
    anchors = {v.task_id: v for v in views if v.is_canonical and int(v.test_index) == 0}
    if sorted(anchors) != sorted(challenges):
        raise ValueError("Missing canonical anchors")
    records, metadata = load_eval_join_bundle(args.eval_join)
    if (metadata["query_manifest_sha256"] != query_manifest_sha256(views)
            or metadata["eval_artifact_contract_sha256"] != config.eval_artifact_contract_sha256
            or metadata["final_root_manifest_sha256"] != config.eval_artifacts.root_manifest_sha256
            or len(records) != len(views)):
        raise ValueError("Evaluation join, data or configuration changed")
    bank = load_vector_bank(config.eval_artifacts) if arm == "circuit" else None
    context = DistributedContext(rank=0, local_rank=0, world_size=1, device=torch.device("cuda"))
    system, tokenizer, _, model = build_evaluation_system(
        config, context=context, checkpoint=args.checkpoint, expected_checkpoint_identity=identity)
    model.requires_grad_(False)
    doc = {"arm": arm, "base_sha256": ttft.base_sha(), "generator_step": 300,
           "generator_sha256": ttft.file_sha(args.checkpoint / "parameter_generator.pt"),
           "anchor_rule": "first_test_canonical_v1", "tasks": {}}
    destination.parent.mkdir(parents=True, exist_ok=True)
    for task, view in sorted(anchors.items()):
        record = records[int(view.query_index)]
        if int(record.query_index) != int(view.query_index):
            raise ValueError("Query join order changed")
        vector = bank.vectors((record.event_key,)) if bank is not None else torch.zeros(1, 59)
        with torch.no_grad():
            raw = _generate_lora(system, tokenizer, [view.prompt], circuit_vectors=vector,
                                 circuit_present=torch.tensor([bank is not None]), device=context.device)
            system.controller._validate_state(raw)
        factors = {key: value.detach().cpu().clone() for key, value in raw.items()}
        if any(not value.isfinite().all() for value in factors.values()):
            raise ValueError(f"Nonfinite update for {task}")
        rows = build_support_rows(task, challenges[task], tokenizer, ROOT)
        path = ttft.factor_path(arm, task)
        torch.save(factors, path)
        doc["tasks"][task] = {"file_sha256": ttft.file_sha(path),
                              "support_rows_sha256": rows_identity(rows)}
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(doc, stream, indent=2, sort_keys=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "checkpoint", "train-join", "eval-join"):
        parser.add_argument("--" + name, type=Path, required=True)
    export(parser.parse_args())
