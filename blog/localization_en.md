## 5. Can HyperNet Help Locate Functional Nodes in the Base Model?

Section 4.3 examined which features inside C-HyperNet help the base model combine atomic skills. We now ask whether C-HyperNet can help us locate the nodes that support a particular skill in the base model itself.

Consider OR-R and OR-L. Both introduce a disjunction, but they use different premises. Ablating a group of nodes might disrupt both tasks equally. To locate nodes specific to OR-R, we want the ablation to impair OR-R while largely preserving OR-L and the other atomic tasks.

### 5.1. How HyperNet Assists Feature Selection

We target AND, OR-L, OR-R, and ID (direct premise citation) in turn. *Direct* uses attribution and ablation in the base model to rank candidate features. *Joint* also asks how removing each candidate from the circuit affects task-specific features in C-HyperNet (Figure 6).

*Identify task features in HyperNet.* We freeze C-HyperNet after atomic training and use a sparse autoencoder to decompose its activations during LoRA generation. On development problems, we use attribution to find candidate groups, ablate their decoded contributions, and regenerate the LoRA. We fix a group $S$ whose removal preferentially impairs the target task. We call its activations the *task readout*.

*Trace the response to a circuit edit.* Each candidate $f$ is a transcoder feature in a base-model MLP. We remove all occurrences of $f$ and their incident edges from a copy of the circuit. We recompute the circuit vector and run C-HyperNet again with the same query. Joint favors candidates whose removal changes the task readout more on the target than on the other three tasks. We normalize the changes to account for differences in activation scale.

*Test the selected groups in the base model.* For each target, we fix two equally sized groups on development data. We then ablate each group separately in the original base model without LoRA. Both methods use the same fresh problems, 100 per atomic task, with a separate set for each target.

![HyperNet-assisted feature selection](assets/hypernet_assisted_localization.png)

*Figure 6. HyperNet-assisted feature selection. Direct uses attribution and ablation in the base model (left). Joint also measures how a fixed group of task features $S$ in C-HyperNet responds when we remove a candidate $f$ from the circuit (right). We test both selected groups on fresh problems by ablating them in the original base model without LoRA.*

### 5.2. How Selective Are the Effects of Ablation?

Let $b_i$ and $a_i$ count correct first tactics on task $i$ before and after ablation. We measure the relative loss on the target $t$ and the relative change on the other three tasks,

$$
L=\frac{b_t-a_t}{b_t},\qquad C=\frac{\sum_{i\ne t}|b_i-a_i|}{\sum_{i\ne t}b_i}.
$$

Taking the absolute change for each task prevents a gain on one task from canceling a loss on another. For $C>0$, the selectivity ratio $R=L/C$ measures how concentrated the effect is on the target.

**Table 9.** Functional selectivity of base-model features selected by Direct and Joint. Higher $R$ indicates greater selectivity. The mean gives each target equal weight.

| | Target $L$ (%) | | Others $C$ (%) | | Ratio $R$ | |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Task** | **Direct** | **Joint** | **Direct** | **Joint** | **Direct** | **Joint** |
| AND | 32.35 | 35.29 | 14.49 | 13.04 | 2.23 | **2.71** |
| OR-L | 41.46 | 43.90 | 6.29 | 5.59 | 6.59 | **7.85** |
| OR-R | 68.00 | 52.00 | 42.07 | 18.62 | 1.62 | **2.79** |
| ID | 59.72 | 56.94 | 14.81 | 8.33 | 4.03 | **6.83** |
| Mean selectivity across tasks | | | | | 3.62 | **5.04** |

Across all four targets, Joint yielded smaller overall changes on the other tasks and higher selectivity estimates than Direct (Table 9 and Appendix D). For AND and OR-L, ablating the Joint group caused a larger loss on the target. For OR-R and ID, the target loss was smaller, but the effects on the other tasks shrank by a larger proportion.
