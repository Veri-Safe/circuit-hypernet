# Selecting and testing base-model features

**Task readouts.** For each target we seek a group of C-HyperNet features whose ablation reduces target accuracy by $L\geq40\%$ with a gap $L-C$ of more than 10 percentage points. For OR-R, no group met both criteria. Among groups that passed the SAE fidelity check and had positive $L$ and $L-C$, we chose the one with the largest $L-C$. The OR-R readout remains exploratory.

**Selecting base-model groups.** Direct ranks groups with $L>0$ by $R$. Joint combines base-model attribution with the new SAE readout and matches Direct’s group size. On development data, Joint prioritizes groups with $L\geq40\%$ before ranking by $R$. Because the selection criteria also differ, we cannot isolate the contribution of the readout.

**Evaluation on fresh problems.** For each target, we ablated the two fixed groups separately in the original base model without LoRA. Table 12 reports the counts used to compute Table 9.

**Paired comparison.** We report paired intervals for $G=L_{\mathrm{Joint}}C_{\mathrm{Direct}}-L_{\mathrm{Direct}}C_{\mathrm{Joint}}$, using fractions for $L$ and $C$. When both values of $C$ are positive, $G$ has the same sign as $R_{\mathrm{Joint}}-R_{\mathrm{Direct}}$.

**Table 12.** Correct answers before and after ablation in the original base model. Each four-tuple gives the counts for AND, OR-L, OR-R, and ID, in order (100 problems per task). The last column gives the paired 95% interval for $G$.

| Target | Before | Direct ablation | Joint ablation | 95% interval for $G$ |
| --- | ---: | ---: | ---: | ---: |
| AND | 34/34/39/65 | 23/33/28/73 | 22/33/28/71 | [−0.00061, 0.02341] |
| OR-L | 35/41/36/72 | 38/24/40/74 | 37/23/40/74 | [−0.00283, 0.01444] |
| OR-R | 46/31/25/68 | 29/20/8/35 | 48/36/12/48 | [−0.00383, 0.18182] |
| ID | 35/38/35/72 | 29/34/29/29 | 34/36/29/31 | [−0.00103, 0.06744] |

**Scope.** Ablation measures which features affect performance. Choosing where to edit weights is a separate question. In factual knowledge editing, [Hase et al. (2023)](https://proceedings.neurips.cc/paper_files/paper/2023/hash/3927bbdcf0e8d1fa8aa23c26f358a281-Abstract-Conference.html) found that causal tracing did not reliably predict which MLP layer would be most effective to edit.
