# Circuit-HyperNet: Learning to Generate Weight Updates from Model Circuits

A frozen model answers a query once. Circuit-HyperNet reads the query and a summary of that first attempt’s attribution graph, then generates a temporary LoRA update for the model’s second attempt on the same query.

<p>
  <a href="https://hitzjq.github.io/Circuit-HyperNet-Blog/" title="Read the research blog"><img src="docs/assets/buttons/blog.png" width="82" height="32" alt="Read the research blog"></a>&#8201;
  <a href="https://hitzjq.github.io/Circuit-HyperNet-Blog/Circuit-HyperNet.pdf" title="View the research report (PDF)"><img src="docs/assets/buttons/report.png" width="79" height="32" alt="View the research report (PDF)"></a>&#8201;
  <a href="https://doi.org/10.5281/zenodo.25627093" title="Cite this work on Zenodo"><img src="docs/assets/buttons/cite.png" width="106" height="32" alt="Cite this work on Zenodo"></a>
</p>

<p align="center">
  <a href="https://hitzjq.github.io/Circuit-HyperNet-Blog/#method">
    <img src="blog/assets/method_overview.png" width="680" alt="In the Lean experiment, a hypernetwork reads the query and a 397-dimensional summary of the first pass, then generates a LoRA for the frozen model’s second pass.">
  </a>
</p>

## Run the experiments

- [Lean](experiments/lean/README.md) measures first-tactic accuracy on atomic tasks and held-out compositions. Start with the [evaluation setup](experiments/lean/evaluation/README.md) and the [fold settings](experiments/lean/training/folds.csv).
- [ARC-AGI-1](experiments/arc_agi_1/README.md) measures task-mean exact@2 for direct inference and test-time fine-tuning. See the [model parameters](experiments/arc_agi_1/parameters.json) and [run commands](experiments/arc_agi_1/README.md#reproduction).

The [reproduction guide](docs/reproduction.md) explains how to prepare the workspace and score your own runs. The [paper](blog/Circuit-HyperNet.pdf) and [article](blog/article_en.md) contain the reported results.

## Reported ablation results

For Sections 4.3 and 5, this release provides the reported results and the final base-model node lists. It does not include the feature selection or ablation scripts for these two analyses.

### Base-model feature groups

[Table 9](blog/Circuit-HyperNet.pdf#page=10) reports the selectivity ratio R for the [fixed node groups](experiments/lean/analysis/base_localization/selected_nodes.csv). A higher R means a larger relative loss on the target task per unit of change on the other three tasks. Direct and Joint used the same test problems for each target.

| Target | Nodes per group | Direct R | Joint R |
| --- | ---: | ---: | ---: |
| AND | 1,377 | 2.23 | 2.71 |
| OR-L | 512 | 6.59 | 7.85 |
| OR-R | 512 | 1.62 | 2.79 |
| ID | 128 | 4.03 | 6.83 |
| **Mean** | | **3.62** | **5.04** |

[Table 12](blog/localization_results_en.md) gives the underlying counts and paired 95% intervals. The estimates compare the selected groups. Direct and Joint used different selection criteria.

### HyperNet feature groups

[Table 7](blog/Circuit-HyperNet.pdf#page=9) reports selectivity in percentage points. The per-target values show the mean ± SD across five evaluation seeds. See the [counts and error patterns](experiments/lean/analysis/composition_ablation/README.md).

| Held-out family | C-HyperNet | Query-only |
| --- | ---: | ---: |
| And-Or | 63.29 ± 2.98 | −6.50 ± 10.07 |
| Nested OR | 26.02 ± 2.01 | 22.87 ± 4.92 |
| **Mean** | **44.66** | **8.18** |

## Explore the implementation

- **Lean.** Trace the [circuit summary](experiments/lean/circuits/descriptor_v2_397.py), [LoRA generator](experiments/lean/adapters/parameter_generator.py), and [second pass](experiments/lean/adapters/runtime.py). See the [atomic probe code](experiments/lean/analysis/atomic_probes/README.md) and [ablation results](#reported-ablation-results).
- **ARC-AGI-1.** Follow the generated adapter into [direct inference](experiments/arc_agi_1/direct_inference/evaluate.py) or use it to [initialize test-time fine-tuning](experiments/arc_agi_1/test_time_finetuning/warmstart.py).

The [Markdown article](blog/article_en.md) links to figures and supporting pages online. Download the [PDF](blog/Circuit-HyperNet.pdf) for offline reading.

## CPU checks

From the repository root, install the review dependencies and run the component tests.

```shell
python -m pip install -r requirements-review.txt
python -m pytest -q
```

The [reproduction guide](docs/reproduction.md) explains how to generate Lean inputs, train local models and prepare the external ARC-AGI-1 resources. Run the small Lean training check with `python experiments/lean/reproduce.py smoke`.
