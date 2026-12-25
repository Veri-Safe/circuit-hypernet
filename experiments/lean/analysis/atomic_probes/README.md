# Atomic probes

Train Base and the atomic-stage C-HyperNet first, including circuit inputs for the atomic training set. Generate the evaluation suites. From the repository root, set `RUN` to the absolute run directory and run

```sh
python experiments/run.py experiments/lean/analysis/atomic_probes/run_four_way_token_probe.py clean --run-dir "$RUN"
python experiments/run.py experiments/lean/circuits/prepare.py vectors --run-dir "$RUN" --input "$RUN/data/probe.jsonl"
python experiments/run.py experiments/lean/analysis/atomic_probes/run_four_way_token_probe.py run --run-dir "$RUN"
```

The first command removes the two distractors from the composition rows in Suite 1. Compute fresh circuit vectors for these queries. The last command trains separate heads on the original atomic training set and scores the three representations in the [scoring protocol](../../results/atomic_probes/REPORT.md). To run one route at a time, pass `--route base_query2048`, `--route circuit1024` or `--route hn_query1024`. The optional `query_only_hn1024` route requires a trained Query-only model. Each route writes its own head, scores, and summary under `analysis/probe` in the run directory. Start with a fresh output directory when repeating a fit.
