# Lean evaluation

Run [training](../training/README.md) first. The [generator](generate.py) creates two suites for each of five seeds. Each suite contains 500 examples for each of four atomic and five composition families. The scorer regenerates the rows to verify order and content before decoding. It extracts the first tactic and compares it exactly with the reference.

From the repository root, check the suite definitions or evaluate all trained models.

```sh
python experiments/lean/evaluation/evaluate_published.py --check
python experiments/lean/reproduce.py evaluate
```

## Score one model

The examples below evaluate one composition fold and summarize that fold alone. The launcher resolves the output path inside its workspace. The standalone summary command accepts a path relative to the checkout.

```sh
python experiments/run.py experiments/lean/evaluation/fresh_eval.py --method C-HyperNet --stage composition --held-out T_and_or --output runs/example
python experiments/lean/evaluation/summarize.py --single .circuit-workspace/runs/example
```

Use a different output directory for each evaluation. For `atomic` or `zero_shot`, omit `--held-out`. Available methods are `Base`, `C-HyperNet`, `Query-only`, `Hidden` and `Raw-weight`. For `composition`, replace `Base` with `"Direct SFT"`. Choose one family from `T_and_or`, `T_or_and`, `T_and_or_and`, `T_nested_and` and `T_nested_or`.

The default control is `matched`. For C-HyperNet composition folds, `--control within_family_swap` permutes vectors within each family and `--control token_masked` masks the circuit token. The `batch_shuffle` control loads the student trained with shuffled circuit inputs.

## Aggregate the complete benchmark

```sh
python experiments/lean/evaluation/summarize.py --runs .circuit-workspace/runs/lean/evaluation
```

The [summarizer](summarize.py) checks that methods evaluated the same questions, that each task has exactly 500 answers and that correctness flags agree with the saved tactics. It reports a score for each seed, the mean and the sample standard deviation. Use `--single` for an individual run. The `--runs` option expects the full set of methods, folds and controls.
