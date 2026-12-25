# Lean training

Run the commands from the checkout root. The launcher resolves relative run
directories inside its workspace. Use the same run directory when generating
data, training and evaluating a model.

## Check the pipeline

This small CPU check generates its own tokenizer and training fixtures, fits a
tiny Base for one step, runs one Direct SFT step with mixed replay and evaluates
both on validation problems. It uses separate files from a full run.

```sh
python experiments/run.py experiments/lean/evaluation/generate.py --run-dir runs/check --smoke
python experiments/run.py experiments/lean/training/train.py --run-dir runs/check --stage base --method Base --device cpu --smoke
python experiments/run.py experiments/lean/training/train.py --run-dir runs/check --stage composition --method "Direct SFT" --held-out T_and_or --device cpu --smoke
```

## Train the Base and adapters

[settings.json](settings.json) defines the model, optimizer, batch sizes and
validation schedule. [folds.csv](folds.csv) gives the learning rates, gate,
distillation weight and training budget for each method and held-out family.

```sh
python experiments/run.py experiments/lean/evaluation/generate.py --run-dir runs/lean
python experiments/run.py experiments/lean/training/train.py --run-dir runs/lean --stage base --method Base
python experiments/run.py experiments/lean/training/train.py --run-dir runs/lean --stage atomic --method Query-only
python experiments/run.py experiments/lean/training/train.py --run-dir runs/lean --stage atomic --method Raw-weight
```

The Base draws fresh atomic problems from the narrow renderer. The other
methods read the generated rows in `data/`. Raw-weight derives its projection
cache directly from the local Base.

Prepare [circuit features](../circuits/) from the trained Base. C-HyperNet reads one preprocessed vector for each row of
`atomic.jsonl`, `composition.jsonl` and `validation.jsonl`, stored as
`atomic.vectors.pt`, `composition.vectors.pt` and `validation.vectors.pt`.
The Hidden projection uses the training split and writes aligned
`*.hidden.pt` tensors.

```sh
python experiments/run.py experiments/lean/circuits/prepare.py traces --run-dir runs/lean
python experiments/run.py experiments/lean/circuits/prepare.py transcoders --run-dir runs/lean
python experiments/run.py experiments/lean/circuits/prepare.py vectors --run-dir runs/lean
python experiments/run.py experiments/lean/training/train.py --run-dir runs/lean --stage atomic --method C-HyperNet
python experiments/run.py experiments/lean/analysis/hidden/prepare_hidden397.py --run-dir runs/lean
python experiments/run.py experiments/lean/training/train.py --run-dir runs/lean --stage atomic --method Hidden
```

## Train a composition fold

After atomic training, use the matching adapter as the starting point and the
frozen teacher. Direct SFT uses the Base for both roles. Each update combines
384 examples from four seen composition families and 128 atomic examples.
Distillation applies to the atomic response tokens only. Select the earliest
checkpoint with the highest strict first-tactic accuracy on the four seen
composition families. The atomic stage uses only the four atomic families
for validation.

```sh
python experiments/run.py experiments/lean/training/train.py --run-dir runs/lean --stage composition --method C-HyperNet --held-out T_and_or
python experiments/run.py experiments/lean/training/train.py --run-dir runs/lean --stage batch_shuffle --method C-HyperNet --held-out T_and_or
```

Repeat the composition command for the remaining method and family pairs in
[folds.csv](folds.csv). The batch-shuffle control applies only to C-HyperNet.
It permutes student inputs over the complete training batch before splitting
it into smaller batches, while keeping the teacher inputs matched.

Use `--micro-batch-size` to change how many examples are processed together
during gradient accumulation. `--eval-batch-size` controls validation.
Training writes `best.pt` and `resolved_config.json` under
`models/<stage>/<method>/<family>/`. The method directory is lowercase with
spaces replaced by underscores. Base and atomic runs use `all` for the family.
Use a separate run directory to repeat a completed run. See
[evaluation](../evaluation/) to run the held-out suites.
