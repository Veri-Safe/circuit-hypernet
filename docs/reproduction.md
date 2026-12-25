# Running Circuit-HyperNet

Use Python 3.11 or later. Run the commands below from the checkout root in a clean environment. The [Lean guide](../experiments/lean/README.md) builds the tokenizer, data, Base model, circuit features and adapters locally. The [ARC-AGI-1 guide](../experiments/arc_agi_1/README.md) lists the external model, datasets, libraries and preparation steps for the grid experiments.

## Check the installation

```sh
python -m pip install -r requirements-review.txt
python -m pytest -q
python experiments/lean/evaluation/evaluate_published.py --check
python experiments/lean/reproduce.py smoke
```

The smoke run trains a small tokenizer and takes one training step each for the Base and Direct SFT. It also evaluates both on generated validation examples. It uses `runs/check` and cannot be scored as a benchmark run. To repeat it, specify a fresh `--run-dir`.

## Workspace

[The launcher](../experiments/run.py) maps the [released source files](../experiments/paths.tsv) into `.circuit-workspace`. Relative run paths in the launched process are interpreted there. Pass `--workspace` before the script path to put everything outside the checkout. Use the same workspace for every step. The launcher checks its copied files before refreshing them and leaves your generated data in place.

```sh
python experiments/lean/reproduce.py all --workspace ../circuit-work --plan
python experiments/run.py --workspace ../circuit-work experiments/lean/evaluation/generate.py --part suites
```

The first command prints the Lean benchmark workflow without starting it. The second generates just the ten evaluation suites. For a full run, start in an empty workspace and use `python experiments/lean/reproduce.py all`. To run individual steps, use the commands in the experiment guides. Give each run a separate directory. The scripts validate dependencies against the inputs produced in that directory.

The [Lean analysis guide](../experiments/lean/README.md#probing-ablation-and-localization) links to the atomic probe commands and the reported results for Sections 4.3 and 5.

The [source manifest](source-files.tsv) contains checksums of the distributed files. It is independent of the generated models and evaluation data.
