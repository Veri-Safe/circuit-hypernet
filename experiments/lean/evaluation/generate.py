"""Regenerate the Lean task families, tokenizer and fixed evaluation suites."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile

from . import protocol as p
from .logic_tasks import TrulyRandomDatasetGenerator
from .summarize import SEEDS


def digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def suite_base(seed, number):
    seed, number = int(seed), int(number)
    if str(seed) not in SEEDS or number not in (1, 2):
        raise ValueError("Unknown evaluation seed or suite")
    if seed == 42:
        return (730_000_000_000, 720_000_000_000)[number - 1]
    return 10**12 + seed * 100_000 + (number - 1) * 50_000


def check_seed_protocol(folder, *, initialize=False):
    """Keep newly generated data separate from historical, unmarked runs."""
    marker = folder / "seed_protocol.txt"
    if initialize and not any(folder.iterdir()):
        marker.write_text(p.SEED_PROTOCOL + "\n", encoding="ascii")
    if not marker.is_file() or marker.read_text(encoding="ascii").strip() != p.SEED_PROTOCOL:
        raise ValueError(f"Expected {p.SEED_PROTOCOL} data in {folder}. Use a fresh run directory.")


def fixed_rows(start, per_task=500):
    samples = p.create_evaluation_dataset(samples_per_task=per_task, seed_base=start)
    return [dict(task=s.task_type, seed=s.seed, query=s.input_text, response=s.output_text)
            for s in samples]


def training_rows(kind, per_task):
    if kind == "atomic":
        assignments = p.stage_b_training_samples(
            global_step=1, global_batch_size=per_task * len(p.ATOMIC_TASKS),
            rank=0, world_size=1, train_tasks=p.ATOMIC_TASKS,
            counts_per_cycle={task: 25 for task in p.ATOMIC_TASKS}, sampling_seed=42)
        renderer = p.STAGE_B_RENDERER_VERSION
    elif kind == "composition":
        assignments = (p.TrainingSample(task, 42_000 + i)
                       for i, task in enumerate(p.COMPOSITION_TASKS * per_task))
        renderer = p.STAGE_B_LEGACY_RENDERER_VERSION
    else:
        raise ValueError(kind)
    for item in assignments:
        query, response = p.generate_sample(item.task_type, item.seed, renderer_version=renderer)
        yield dict(task=item.task_type, seed=item.seed, query=query, response=response)


def train_tokenizer(target, samples):
    import sentencepiece as spm
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        corpus = Path(folder) / "corpus.txt"
        with corpus.open("w", encoding="utf-8", newline="\n") as stream:
            for i in range(samples):
                seed = 42 + i
                task = random.Random(seed).choice(p.ALL_TASKS)
                example = TrulyRandomDatasetGenerator(seed=seed, n_distractors=2).generate_sample(task)
                prompt, response = example.to_input_output()
                stream.write(prompt + "\n" + response + "\n")
        spm.SentencePieceTrainer.train(
            input=str(corpus), model_prefix=str(Path(folder)/"tokenizer"), vocab_size=2048,
            character_coverage=1.0, model_type="bpe", pad_id=0, unk_id=1, bos_id=2, eos_id=3,
            split_by_whitespace=False, split_by_number=True, split_by_unicode_script=True,
            byte_fallback=True, max_sentence_length=16384, normalization_rule_name="identity",
            input_sentence_size=2_000_000, shuffle_input_sentence=True, num_threads=1)
        (Path(folder) / "tokenizer.model").replace(target)


def save_rows(path, rows, tasks, per_task):
    path.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                     dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            for row in rows:
                counts[row["task"]] += 1
                output.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            if counts != {t: per_task for t in tasks}:
                raise ValueError(f"Unexpected task counts in {path.name}: {counts}")
        except BaseException:
            output.close()
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(path)
    print(f"{path}: {sum(counts.values())} examples", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/lean"))
    parser.add_argument("--part", choices=["all", "tokenizer", "validation", "suites",
                                           "atomic", "composition"], default="all")
    parser.add_argument("--smoke", action="store_true", help="Small training fixtures only. No test suites.")
    args = parser.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "42":
        parser.error("Run via experiments/run.py with PYTHONHASHSEED=42")
    folder = args.run_dir / "data"
    folder.mkdir(parents=True, exist_ok=True)
    if args.smoke and args.part == "suites":
        parser.error("Smoke data cannot be used for test suites")
    flag = folder / ".smoke"
    if flag.exists() != args.smoke and any(folder.iterdir()):
        parser.error("Use separate run directories for smoke and full training")
    check_seed_protocol(folder, initialize=True)
    if args.smoke:
        flag.touch()
    parts = ["tokenizer", "validation", "atomic", "composition", "suites"] if args.part == "all" else [args.part]
    for part in parts:
        target = folder / (part + ".jsonl")
        if part == "tokenizer":
            target = folder / "tokenizer.model"
            if target.exists():
                raise FileExistsError(target)
            train_tokenizer(target, 5_000 if args.smoke else 1_000_000)
        elif part == "suites":
            if not args.smoke:
                for seed in SEEDS:
                    for number in (1, 2):
                        target = folder / "suites" / f"{seed}_{number}.jsonl"
                        if target.exists():
                            raise FileExistsError(target)
                        save_rows(target, fixed_rows(suite_base(seed, number)), p.ALL_TASKS, 500)
        else:
            if target.exists():
                raise FileExistsError(target)
            if part == "validation":
                n = 8 if args.smoke else 500
                save_rows(target, fixed_rows(p.PUBLIC_VAL_SEED_BASE, n), p.ALL_TASKS, n)
            else:
                n = 100 if args.smoke else 300_000
                tasks = p.ATOMIC_TASKS if part == "atomic" else p.COMPOSITION_TASKS
                save_rows(target, training_rows(part, n), tasks, n)


if __name__ == "__main__":
    main()
