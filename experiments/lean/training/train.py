"""Train a Lean model from locally generated data, saving the validation winner."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path

import torch

from s5_lean_circuit.composition_loco_retention import (
    RetentionBatchSampler, RetentionExampleRef, atomic_kd_loss_sum, atomic_response_token_mask,
)
from s5_lean_circuit.composition_stage2_permuted import donor_permutation, query_fingerprints
from s5_lean_circuit.hypernet.config import semantic_sha256
from s5_lean_circuit.hypernet.data import TrainingRows, atomic_order, validation_data
from s5_lean_circuit.hypernet.losses import causal_loss_stats_per_example, lora_gate_at_step
from s5_lean_circuit.hypernet.raw_weight import build_s5_raw_weight_cache
from s5_lean_circuit.hypernet.runtime import S5HyperNet, sha256_file
from s5_lean_circuit.modeling import build_model
from s5_lean_circuit.generate import check_seed_protocol
from s5_lean_circuit.protocol import SEED_PROTOCOL, create_stage1_training_batch, stage1_training_samples


ROOT = Path(__file__).resolve().parent
SOURCES = {"Query-only": "query_only", "Raw-weight": "raw_weight", "Hidden": "circuit", "C-HyperNet": "circuit"}


def checkpoint_path(run_dir: Path, method: str, stage: str, held_out: str = "") -> Path:
    return Path(run_dir) / "models" / stage / method.lower().replace(" ", "_") / (held_out or "all") / "best.pt"


def recipe(method: str, stage: str, held_out: str = "", *, smoke: bool = False) -> dict:
    settings = json.loads((ROOT / "settings.json").read_text(encoding="utf-8"))
    shared = settings["adaptation"]
    atomic = settings["atomic_training"]
    mixed = settings["composition_training"]
    base = settings["base"]
    if stage in ("base", "atomic") and held_out:
        raise ValueError("Only a composition run has a held-out family")
    if stage == "base" and method == "Base":
        params = {}
        optimizer = base["training"]
        steps = optimizer["steps"]
        validations = list(range(optimizer["validation_interval"], steps + 1, optimizer["validation_interval"]))
    elif stage == "atomic" and method in SOURCES:
        params = atomic[method]
        optimizer = settings["hypernet"]
        steps = shared["scheduler_steps"]
        validations = params.get("validation_steps", atomic["validation_steps"])
    elif stage in ("composition", "batch_shuffle") and held_out in shared["composition_families"]:
        if stage == "batch_shuffle" and method != "C-HyperNet":
            raise ValueError("The shuffled student uses circuit conditioning")
        with (ROOT / mixed["fold_settings"]).open(encoding="utf-8", newline="") as handle:
            matches = [r for r in csv.DictReader(handle) if r["method"] == method and r["held_out"] == held_out]
        if len(matches) != 1:
            raise ValueError("Expected one recipe for the method and held-out family")
        params = {k: float(v) for k, v in matches[0].items() if v and k not in ("method", "held_out")}
        if params["validation_total"] != 4 * mixed["validation_per_seen_family"]:
            raise ValueError("Inconsistent number of seen-family validation examples")
        optimizer = mixed["direct_sft"] if method == "Direct SFT" else settings["hypernet"]
        steps = int(params["scheduled_run_steps"])
        validations = ([0, 1000, *range(2000, steps + 1, 2000)] if steps == 12000
                       else [0, 1000, 2000, 4000, 8000, 16000, 24000, 32000, 38000])
    else:
        raise ValueError("Invalid method, stage or held-out family")
    if smoke:
        if method in SOURCES:
            raise ValueError("The small shape check supports Base and Direct SFT only")
        base["model"].update(n_layer=1, n_head=2, d_head=16, d_model=32, d_mlp=64,
                             d_pos_emb=8, grad_checkpointing=False, flash=False)
        shared.update(global_batch_size=16, micro_batch_size=4)
        mixed.update(atomic_examples_per_batch=4, composition_examples_per_batch=12,
                     validation_per_seen_family=1)
        atomic["validation_per_atomic_family"] = 1
        steps, validations = 1, [1]
    return dict(method=method, stage=stage, held_out=held_out, model=base["model"], smoke=smoke,
                params=params, steps=steps, validations=validations, optimizer=optimizer,
                adaptation=shared, atomic=atomic, mixed=mixed)


def _base_path(run_dir):
    return checkpoint_path(run_dir, "Base", "base")


def _attach(base, method, seed):
    base.config.grad_checkpointing = False
    cache = build_s5_raw_weight_cache(base) if method == "Raw-weight" else None
    return S5HyperNet(base, seed=seed, condition_source=SOURCES[method], raw_weight_cache=cache,
                      raw_fusion_mode="query_cross" if cache is not None else "p2e")


def _payload(path):
    cfg = json.loads(path.with_name("resolved_config.json").read_text(encoding="utf-8"))
    digest = cfg.pop("config_sha256")
    obj = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    if digest != semantic_sha256(cfg) or obj["config_sha256"] != digest:
        raise ValueError(f"Checkpoint configuration mismatch in {path}")
    return cfg, obj


def load_model(run_dir: Path, method: str, stage: str, held_out: str, device: torch.device):
    """Load a trained model and validate the local tokenizer and frozen weights."""
    run_dir = Path(run_dir)
    path = checkpoint_path(run_dir, method, stage, held_out)
    config, obj = _payload(path)
    # Pre-split checkpoints and their original data have no protocol marker.
    if "seed_protocol" in config or (run_dir / "data/seed_protocol.txt").exists():
        check_seed_protocol(run_dir / "data")
        if config.get("seed_protocol") != SEED_PROTOCOL:
            raise ValueError("Checkpoint and data use different seed protocols")
    expected = (method, stage, held_out)
    for item in (config, obj):
        if (item["method"], item["stage"], item["held_out"]) != expected:
            raise ValueError("Model role does not match checkpoint")
    if sha256_file(run_dir / "data/tokenizer.model") != config["tokenizer_sha256"]:
        raise ValueError("Tokenizer changed since training")
    if method in SOURCES:
        if sha256_file(_base_path(run_dir)) != config["base_sha256"]:
            raise ValueError("Frozen Base differs from the one used for training")
        base = load_model(run_dir, "Base", "base", "", torch.device("cpu"))
        model = _attach(base, method, config["adaptation"]["seed"])
        model.load_trainable_state_dict(obj["model_state_dict"])
    else:
        model = build_model(config["model"])
        model.config.grad_checkpointing = False
        model.load_state_dict(obj["model_state_dict"], strict=True)
    model.gate = float(obj["gate"])
    return model.to(device).eval()


def save_checkpoint(path, config, model, step, gate):
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = semantic_sha256(config)
    path.with_name("resolved_config.json").write_text(
        json.dumps(dict(config, config_sha256=digest), indent=2) + "\n", encoding="utf-8")
    state = model.trainable_state_dict() if config["method"] in SOURCES else model.state_dict()
    payload = dict(model_state_dict=state, config_sha256=digest, step=step, global_step=step,
                   method=config["method"], stage=config["stage"], held_out=config["held_out"], gate=gate)
    part = path.with_suffix(".tmp")
    torch.save(payload, part)
    part.replace(path)


def batches(config, data_dir, tokenizer):
    shared = config["adaptation"]
    size, seed = shared["global_batch_size"], shared["seed"]
    if config["stage"] == "base":
        for step in range(1, config["steps"] + 1):
            samples = stage1_training_samples(model_seed=seed, global_step=step, global_batch_size=size,
                                             rank=0, world_size=1, total_steps=config["steps"],
                                             schedule_type="atomic_only")
            ids = create_stage1_training_batch(tokenizer, samples=samples, surface_family="narrow",
                                               n_ctx=shared["context_tokens"],
                                               n_distractors=config["optimizer"]["n_distractors"])
            yield {"inputs": ids}
        return
    sources = {"atomic": TrainingRows(data_dir, "atomic", config, tokenizer)}
    atomic = sources["atomic"]
    if config["held_out"]:
        mixed = config["mixed"]
        sources["composition"] = TrainingRows(data_dir, "composition", config, tokenizer)
        sampler = RetentionBatchSampler(
            sources["composition"].pools, atomic.pools, seed=seed,
            atomic_per_batch=mixed["atomic_examples_per_batch"],
            composition_per_batch=mixed["composition_examples_per_batch"])
    for step in range(config["steps"]):
        if config["held_out"]:
            refs = sampler.global_batch(step)
        else:
            epoch, slot = divmod(step, math.ceil(len(atomic) / size))
            if slot == 0:
                order = atomic_order(len(atomic), size, seed, epoch)
            refs = [RetentionExampleRef("atomic", "", int(i)) for i in order[slot*size:(slot+1)*size]]
        batch = {}
        for field in ("inputs", "queries", "offsets", "side"):
            if getattr(atomic, field) is not None:
                batch[field] = torch.stack([getattr(sources[r.source], field)[r.index] for r in refs])
        batch["inputs"] = batch["inputs"].long()
        batch["queries"] = batch["queries"].long()
        if config["held_out"]:
            batch["kd"] = atomic_response_token_mask(
                batch["inputs"], response_start=batch["offsets"],
                input_lengths=batch["inputs"].ne(0).sum(1),
                is_atomic=torch.tensor([r.source == "atomic" for r in refs]),
                special_token_ids=(0, 1, 2, 3))
        if config["stage"] == "batch_shuffle":
            marks = query_fingerprints(batch["queries"], batch["queries"].ne(0))
            donors, _ = donor_permutation(marks, seed=mixed["batch_shuffle_control"]["permutation_seed"], step=step)
            batch["student_side"] = batch["side"][donors]
        yield batch


def optimizer_for(model, config):
    params, opt = config["params"], config["optimizer"]
    if config["method"] in SOURCES:
        groups = model.parameter_groups(
            pg_lr=params["generator_lr"], query_lr_multiplier=params["query_lr_multiplier"],
            circuit_lr_multiplier=params.get("side_mlp_lr_multiplier", 2.0),
            raw_encoder_lr=params.get("raw_encoder_lr"), raw_output_lr=params.get("raw_output_lr"),
            weight_decay=opt["weight_decay"])
    else:
        groups = [{"params": model.parameters(),
                   "lr": params["base_lr"] if config["held_out"] else opt["learning_rate"]}]
    optimizer = torch.optim.AdamW(groups, betas=tuple(opt["adam_betas"]), weight_decay=opt["weight_decay"])
    for group in optimizer.param_groups:
        group["initial_lr"] = group["lr"]
    return optimizer


def schedule(optimizer, config, step):
    shared, params = config["adaptation"], config["params"]
    horizon = shared["scheduler_steps"]
    warmup = round(horizon * shared["warmup_fraction"])
    if config["stage"] == "base":
        warmup = config["optimizer"]["warmup_steps"]
        floor = 1.0
    elif config["stage"] == "atomic":
        floor = config["atomic"]["cosine_min_lr_ratio"]
    elif config["method"] == "Direct SFT":
        floor = config["optimizer"]["cosine_min_lr_ratio"]
    else:
        floor = config["mixed"]["hypernet_cosine_min_lr_ratio"]
    for group in optimizer.param_groups:
        n = params.get("raw_warmup_steps", warmup) if group.get("name", "").startswith("raw_") else warmup
        if step <= n:
            factor = step / n
        else:
            progress = min(1.0, (step - n) / (horizon - n))
            factor = floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))
        group["lr"] = group["initial_lr"] * factor


def batch_loss(model, teacher, config, batch, gate, n_tokens, n_kd):
    ids = batch["inputs"]
    labels = ids.masked_fill(ids == 0, -100)
    params, opt = config["params"], config["optimizer"]
    hypernet = config["method"] in SOURCES
    if hypernet:
        query = batch["queries"]
        with torch.no_grad():
            frozen = causal_loss_stats_per_example(model.base_logits(ids), labels)[1]
        output = model(query_ids=query, query_mask=query.ne(0), input_ids=ids, labels=labels,
                       vector397=batch.get("student_side", batch.get("side")), frozen_base_ce=frozen,
                       gate_multiplier=gate)
        logits = output["logits"]
        penalty = opt["base_preservation_coefficient"] * output["base_preservation_hinge"].sum()
        penalty += opt["effective_delta_l2"] * output["effective_delta_l2"].sum()
        loss = output["loss_sum"] / n_tokens + penalty / config["adaptation"]["global_batch_size"]
    else:
        logits = S5HyperNet._logits_from_output(model(ids))
        loss = causal_loss_stats_per_example(logits, labels)[0].sum() / n_tokens
    if teacher is not None and batch["kd"].any():
        # Keep the teacher's circuit matched even in the donor-shuffle control.
        with torch.no_grad():
            if hypernet:
                state = teacher.generate_lora(query, query.ne(0), batch.get("side"), gate_multiplier=teacher.gate)
                with teacher.controller.activate(state):
                    teacher_logits = teacher.base_logits(ids)
            else:
                teacher_logits = S5HyperNet._logits_from_output(teacher(ids))
        kd, _ = atomic_kd_loss_sum(logits, teacher_logits, batch["kd"],
                                   temperature=config["mixed"]["distillation"]["temperature"])
        loss = loss + params["kd_weight"] * kd / n_kd
    return loss


def _initialize(run_dir, config, device):
    method = config["method"]
    if method == "Base":
        return build_model(config["model"]).to(device), None
    config["base_sha256"] = sha256_file(_base_path(run_dir))
    base_cfg, payload = _payload(_base_path(run_dir))
    del payload
    if base_cfg["model"] != config["model"] or base_cfg["smoke"] != config["smoke"]:
        raise ValueError("Base and downstream model configurations must match")
    if config["stage"] == "atomic":
        base = load_model(run_dir, "Base", "base", "", torch.device("cpu"))
        return _attach(base, method, config["adaptation"]["seed"]).to(device), None
    parent = ("Base", "base", "") if method == "Direct SFT" else (method, "atomic", "")
    config["parent_sha256"] = sha256_file(checkpoint_path(run_dir, *parent))
    model = load_model(run_dir, *parent, device)
    teacher = load_model(run_dir, *parent, device).requires_grad_(False)
    if method == "Direct SFT":
        model.config.grad_checkpointing = config["model"]["grad_checkpointing"]
    return model, teacher


def train(run_dir, config, device, micro_batch_size=None, eval_batch_size=16):
    from sentencepiece import SentencePieceProcessor
    from s5_lean_circuit.fresh_eval import score_rows

    run_dir = Path(run_dir)
    device = torch.device(device)
    shared = config["adaptation"]
    method = config["method"]
    dest = checkpoint_path(run_dir, method, config["stage"], config["held_out"])
    if dest.exists():
        raise FileExistsError(f"Refusing to overwrite {dest}. Use a separate run directory for a new run.")
    random.seed(shared["seed"])
    torch.manual_seed(shared["seed"])
    if config["smoke"]:
        torch.set_num_threads(1)
    data = run_dir / "data"
    check_seed_protocol(data)
    if (data / ".smoke").exists() != config["smoke"]:
        raise ValueError("Use separate run directories for smoke checks and full runs")
    config["seed_protocol"] = SEED_PROTOCOL
    config["tokenizer_sha256"] = sha256_file(data / "tokenizer.model")
    tokenizer = SentencePieceProcessor(model_file=str(data / "tokenizer.model"))
    if [tokenizer.pad_id(), tokenizer.unk_id(), tokenizer.bos_id(), tokenizer.eos_id()] != [0, 1, 2, 3]:
        raise ValueError("Expected pad, unknown, start and end token IDs 0, 1, 2 and 3")
    if config["smoke"]:
        config["model"]["vocab_size"] = tokenizer.vocab_size()
    if tokenizer.vocab_size() != config["model"]["vocab_size"]:
        raise ValueError("Unexpected tokenizer vocabulary size")
    micro = shared["micro_batch_size"] if micro_batch_size is None else micro_batch_size
    if min(micro, eval_batch_size) < 1:
        raise ValueError("Batch sizes must be positive")
    config["micro_batch_size"] = micro
    rows, vectors = validation_data(data, config)
    model, teacher = _initialize(run_dir, config, device)
    optimizer = optimizer_for(model, config)
    gate = config["params"].get("gate", config["params"].get("gate_max", 1.0))
    dtype = torch.float16 if config["optimizer"]["precision"] == "fp16" else torch.bfloat16
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and dtype == torch.float16)

    @torch.no_grad()
    def validate(step, best):
        model.eval()
        predictions = score_rows(model, tokenizer, rows, vectors, method=method,
                                 device=device, gate=gate, batch_size=eval_batch_size)
        if len(predictions) != len(rows):
            raise RuntimeError("Incomplete validation predictions")
        score = sum(int(item["correct"]) for item in predictions)
        print(f"step {step} validation {score}/{len(rows)}", flush=True)
        # The Base has a fixed preparation budget. Adapters and Direct SFT
        # use the earliest maximum on their own validation families.
        if method == "Base":
            if step == config["steps"]:
                save_checkpoint(dest, config, model, step, gate)
        elif score > best:
            save_checkpoint(dest, config, model, step, gate)
        return max(best, score)

    best = validate(0, -1) if 0 in config["validations"] else -1
    for step, batch in enumerate(batches(config, data, tokenizer), start=1):
        model.train()
        schedule(optimizer, config, step)
        step_gate = gate
        if config["stage"] == "atomic":
            step_gate = lora_gate_at_step(step, total_steps=config["steps"], gate_max=gate,
                                          warmup_ratio=config["atomic"]["gate_warmup_fraction"])
        size = len(batch["inputs"])
        if size != shared["global_batch_size"]:
            raise ValueError("Global batch size differs from configuration")
        n_tokens = int(batch["inputs"][:, 1:].ne(0).sum())
        n_kd = int(batch["kd"].sum()) if "kd" in batch else 0
        if teacher is not None and not n_kd:
            raise ValueError("Replay batch contains no atomic response tokens")
        optimizer.zero_grad(set_to_none=True)
        for first in range(0, size, micro):
            chunk = {k: t[first:first + micro].to(device) for k, t in batch.items()}
            with torch.autocast(device.type, dtype=dtype, enabled=use_amp):
                loss = batch_loss(model, teacher, config, chunk, step_gate, n_tokens, n_kd)
            scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config["optimizer"]["max_grad_norm"],
                                       error_if_nonfinite=not scaler.is_enabled())
        scaler.step(optimizer)
        scaler.update()
        if step in config["validations"]:
            best = validate(step, best)
    if not dest.is_file():
        raise RuntimeError("No checkpoint produced")
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/lean"))
    parser.add_argument("--method", choices=["Base", "Direct SFT", *SOURCES], required=True)
    parser.add_argument("--stage", choices=["base", "atomic", "composition", "batch_shuffle"], required=True)
    parser.add_argument("--held-out", default="")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--micro-batch-size", type=int)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--smoke", action="store_true", help="One tiny Base or Direct SFT integration check")
    args = parser.parse_args()
    config = recipe(args.method, args.stage, args.held_out, smoke=args.smoke)
    print(train(args.run_dir, config, args.device, args.micro_batch_size, args.eval_batch_size))


if __name__ == "__main__":
    main()
