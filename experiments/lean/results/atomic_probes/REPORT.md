# Table 6 scoring protocol

[Run the atomic probes](../../analysis/atomic_probes/README.md) on the base query representation and the two C-HyperNet encodings before fusion. For each of the five composition families, divide successful rankings by 500. Compute the overall rate across all 2,500 examples.

**Training.** Fit a separate attention probe to each frozen representation using 300,000 examples per atomic task. Evaluate on composition problems without further training.

**Score.** Remove both distractor premises and their variables from each Suite 1 problem, preserve the goal and proof, and recompute its circuit. Rank AND, OR-L and OR-R only. AND counts if the goal or proof contains a conjunction, even on an unused branch. Each OR direction counts only if the proof uses it. Every relevant score must strictly exceed every irrelevant score. Ties across the two sets fail. The score ignores order and repetition.

[Probe and ranking code](../../analysis/atomic_probes/core.py) · [Training settings](../../analysis/atomic_probes/four_way_token_probe_v2.json)
