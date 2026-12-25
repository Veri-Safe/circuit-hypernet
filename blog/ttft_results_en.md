# 3.5. Circuit-Guided Adaptation on ARC-AGI-1

To test whether the approach extends beyond symbolic logic proofs, we evaluate C-HyperNet on [ARC-AGI-1](https://arxiv.org/abs/1911.01547) (Chollet, 2019). Each task provides examples of a grid transformation and asks the model to apply the same rule to a new input grid. We either apply the generated LoRA adapter directly or use it to initialize test-time fine-tuning (TTFT).

Our backbone is Qwen3-4B ([Yang et al., 2025](https://arxiv.org/abs/2505.09388)) trained on [RE-ARC](https://arxiv.org/abs/2404.07353) (Hodel, 2024) data, following a grid-adaptation pipeline derived from [NVARC (Sorokin & Puget, 2025)](https://github.com/1ytic/NVARC/blob/main/nvarc_2025.pdf).

We evaluate all 400 public validation tasks (419 test inputs) using task-averaged exact@2. A prediction is correct if either of the two selected candidates exactly matches the target grid (Appendix B). The same validation set is used for checkpoint selection.

#### Applying the generated LoRA directly

C-HyperNet achieves 17.250% exact@2 and Query-only achieves 17.000% with the same training data and update budget. The frozen backbone scores 16.375%, and Direct SFT scores 17.125% under a different training budget.

With the C-HyperNet checkpoint and prompts held fixed, shuffling circuit vectors across views reduces accuracy to 16.125% and disabling circuit conditioning reduces it to 15.000%. These results suggest that C-HyperNet uses circuit information when generating adapters for ARC tasks.

#### Using the generated LoRA as a warm start for TTFT

An ARC prediction receives no credit for a partially correct grid. If the generated adapter captures part of the transformation, it may still provide a useful starting point for learning from the task examples.

Building on prior work on hypernetwork-generated initialization ([Phang et al., 2023](https://arxiv.org/abs/2211.12485)), we test whether a problem-specific initialization improves test-time fine-tuning ([Sun et al., 2020](https://arxiv.org/abs/1909.13231), [Akyürek et al., 2025](https://arxiv.org/abs/2411.07279)).

Both hypernetworks use signals from the original backbone to generate a LoRA adapter for that same backbone. For each ARC task, we fine-tune only the adapter on augmented versions of the task’s input–output examples (Appendix B).

C-HyperNet initialization achieves 47.625% exact@2, 5.00 percentage points above standard initialization (42.625%) and 2.50 points above Query-only initialization (45.125%) (Table 4).

**Table 4.** Task-mean exact@2 on ARC-AGI-1 public validation. Direct inference uses no gradient updates. All TTFT runs use the original backbone.

| Mode | Backbone | Adapter or control | Exact@2 (%) |
| --- | --- | --- | ---: |
| Direct | Original | None | 16.375 |
| | Direct SFT | None | 17.125 |
| | Original | Query-only | 17.000 |
| | Original | C-HyperNet | 17.250 |
| | Original | Shuffled circuits | 16.125 |
| | Original | Masked circuit | 15.000 |
| TTFT | Original | Standard init. | 42.625 |
| | Original | Query-only init. | 45.125 |
| | Original | C-HyperNet init. | 47.625 |
