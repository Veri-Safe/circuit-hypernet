# Lean first-tactic prediction

Given `hp : p` and `hq : q`, one proof of `(p ∧ q) ∨ r` starts with `exact Or.inl (And.intro hp hq)`. The evaluator compares the complete first tactic with the reference.

## From an empty workspace

Install the [dependencies](../../docs/reproduction.md). Run the small training check, inspect the full plan and then start a full run.

```sh
python experiments/lean/reproduce.py smoke
python experiments/lean/reproduce.py all --plan
python experiments/lean/reproduce.py all
```

Use `--workspace` to choose a working directory. The full run defaults to `runs/lean` within that workspace. The smoke check uses its own directory. The five stages below can also run separately, for example `python experiments/lean/reproduce.py data`.

| Stage | What it produces |
| --- | --- |
| `data` | [Tokenizer, training and validation rows, paired test suites](evaluation/generate.py) |
| `base` | A [Base model](training/README.md) trained on the four atomic families |
| `features` | [Traces, transcoders, circuit vectors](circuits/README.md) and [signed Hidden features](analysis/hidden/README.md) |
| `train` | [Atomic adapters and composition folds](training/README.md), including Direct SFT and shuffled training |
| `evaluate` | [Per-question predictions and the aggregate scores](evaluation/README.md) |

## Training and pairing controls

The [model settings](training/settings.json) and [fold recipes](training/folds.csv) define the training budgets and validation schedule. Each composition fold trains with four seen composition families and 25% atomic replay. The training shuffle uses its own student model. The within-family swap and token mask reuse the matched model at evaluation.

## Evaluation

Each of the five evaluation seeds defines two suites. Each suite contains 500 problems per family. The two suites together cover 4,000 atomic and 5,000 composition problems per seed. Score the same questions for every model. The reported mean and sample standard deviation use the five paired suite averages.

## Probing, ablation and localization

- **Section 4.2.** [Run the atomic probes](analysis/atomic_probes/README.md) after training the required models. Set `RUN` to the absolute path of the full run directory.
- **Section 4.3.** [HyperNet feature ablation results](analysis/composition_ablation/README.md) include accuracy changes and paired And-Or proofs.
- **Section 5.** [Base-model localization results](analysis/base_localization/README.md) include the [Direct and Joint node lists](analysis/base_localization/selected_nodes.csv).

The training and evaluation commands above cover the Lean benchmark. Sections 4.3 and 5 are provided as results only.
