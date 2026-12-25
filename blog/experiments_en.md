## 3. Main Experiments

On Lean logic proofs, we examine whether circuit information improves first-tactic accuracy on new instances of familiar atomic tasks (RQ1) and on novel combinations of familiar operations (RQ2). For RQ2, we first evaluate zero-shot transfer to all five composition families after training on atomic tasks alone. We then examine whether training on four composition families helps the model generalize to the fifth. We also extend our evaluation to ARC-AGI-1 grid reasoning, testing the generated LoRA adapters both directly and as an initialization for test-time fine-tuning (TTFT).

![Lean task families](assets/lean_tasks.png)

*Figure 4. The four atomic operations and five compositional task families in Lean, together with an And-Or proof that combines atomic operations within a single tactic.*

### 3.1. Experimental Setup for Lean

We use the [logic task generator of Sheng and Fu (2026)](https://arxiv.org/html/2607.18921v3#S3.SS1) to construct problems in Lean 4 ([de Moura & Ullrich, 2021](https://doi.org/10.1007/978-3-030-79876-5_37)). Given a set of premises and a goal, the model predicts the first Lean tactic (proof command).

Figure 4 illustrates the four atomic operations and five families of compositional goals. A single tactic can combine multiple atomic operations. For example, to prove $(p\land q)\lor r$ given proofs `hp : p` and `hq : q`, the tactic `exact Or.inl (And.intro hp hq)` first constructs a proof of $p\land q$ and then uses it to establish the disjunction.

We randomize proposition names, hypothesis names, and premise order, and include two distractor premises in each problem. We use greedy decoding and count a prediction as correct only if the entire first tactic exactly matches the reference.

**Baselines.** All methods start from the same 415M-parameter decoder-only Transformer trained from scratch on the four atomic tasks (Appendix B). We evaluate the unadapted base model as a baseline. We compare four HyperNet variants that freeze the base model and generate a LoRA adapter for each query. All four receive the problem text but differ in what additional information they receive about the base model.

- **Query-only HyperNet** uses the problem text alone.

- **Raw-weight HyperNet** additionally receives a representation of the base model’s static weights ([Hao et al., 2026](https://arxiv.org/html/2512.08785v1#S3.SS3), [Yang et al., 2026](https://arxiv.org/html/2606.13971v3#S3.SS2)).

- **Hidden-state HyperNet (Hidden)** additionally receives a projection of the base model’s hidden states from its first attempt, matched in dimensionality to the circuit vector.

- **C-HyperNet** additionally receives the circuit vector extracted from the base model’s first attempt.

These comparisons address two questions. First, does providing information about the base model help HyperNet beyond the query alone? Second, does the form of this information matter? Raw-weight provides static model information, whereas Hidden and C-HyperNet capture query-specific computation. Comparing the latter two allows us to examine whether attribution-based features offer an advantage over equally sized hidden-state representations.

At the compositional training stage, we also include **Direct SFT**, which continues training the base-model weights directly.

**Evaluation protocol.** After training on four atomic tasks, we select HyperNet checkpoints using only atomic validation problems. We test on new atomic problems (RQ1) and all five composition families without further training (RQ2). Task families were held out only during supervised adaptation.

For compositional training, we adopt a five-fold leave-one-family-out protocol (Figure 5). For each method, all five folds start from a common atomic checkpoint. Each fold trains on four composition families and tests on the fifth. Atomic problems constitute 25% of each training batch. All methods use the same validation problems from the four training families for checkpoint selection. Appendix B details the training and validation data.

For each of five seeds, we evaluate fixed checkpoints on two test suites. We average accuracy across task families within each suite and then average the two suite scores. We report the mean and sample standard deviation across the five seeds (Appendix E).

![Five-fold evaluation](assets/lean_eval_protocol.png)

*Figure 5. Five-fold evaluation after compositional training. All folds of a method start from the same atomic checkpoint. Each fold trains on four families (blue) and holds out one (orange). For each seed, we average accuracy over the five folds within each suite, then average the two suite means.*

### 3.2. Does Circuit Information Improve Performance on Familiar Tasks? (RQ1)

We first examine whether circuit information helps a hypernetwork generate more effective parameter updates for new problems within familiar task families.

**Table 1.** First-tactic accuracy (%) on new atomic problems (mean ± SD).

| Method | Accuracy (%) |
| --- | ---: |
| Base model | 44.50 ± 1.29 |
| Query-only | 68.78 ± 0.87 |
| Raw-weight | 65.62 ± 0.83 |
| Hidden | 51.86 ± 1.08 |
| **C-HyperNet** | **71.14 ± 0.92** |

Table 1 shows that all four HyperNets outperform the frozen base model. C-HyperNet leads at 71.14%, followed by Query-only at 68.78%.

Hidden achieves 51.86% accuracy despite receiving a vector of the same dimensionality as the circuit vector. This gap suggests that how the base model’s internal computation is represented matters for adaptation.

### 3.3. Can Circuits Improve Zero-Shot Compositional Transfer? (RQ2)

We evaluate atomic-stage checkpoints on all five composition families without further training.

**Table 2.** Zero-shot first-tactic accuracy (%) on composition problems (mean ± SD).

| Method | Accuracy (%) |
| --- | ---: |
| Base model | 0.05 ± 0.02 |
| Query-only | 2.60 ± 0.22 |
| Raw-weight | 3.92 ± 0.33 |
| Hidden | 3.09 ± 0.23 |
| **C-HyperNet** | **6.50 ± 0.40** |

Table 2 shows that C-HyperNet achieves 6.50%, 3.90 percentage points above Query-only (2.60%). Both models solve problems from only two families. C-HyperNet outperforms Query-only on both across all five seeds, averaging 17.92% vs. 7.32% on And-Or and 14.56% vs. 5.68% on Nested OR.

### 3.4. Does Circuit Information Still Help After Compositional Training? (RQ2)

We now test whether circuit information helps a hypernetwork trained on four composition families generalize to a fifth.

We use the five-fold protocol described in Section 3.1 (Figure 5), following the staged evaluation of [Yuan et al. (2025)](https://arxiv.org/abs/2509.25123).

**Table 3.** First-tactic accuracy (%) on held-out composition families (mean ± SD across five seeds).

| Method | Held-out accuracy (%) |
| --- | ---: |
| Direct SFT | 7.14 ± 0.54 |
| Query-only | 7.28 ± 0.42 |
| Raw-weight | 10.18 ± 0.52 |
| Hidden | 9.70 ± 0.45 |
| **C-HyperNet** | **13.39 ± 0.39** |

C-HyperNet achieves the highest mean held-out accuracy (13.39%), outperforming Query-only (7.28%) across all five seeds (Table 3).

The gap is largest on And-Or, where C-HyperNet achieves 42.36% accuracy and Query-only achieves 13.22%. The gap is smaller on Nested OR. Both models average less than 1% accuracy on each of the remaining three families. These three families impose stricter compositional requirements, as every reference tactic involves nested constructors and at least two premises.

### 3.5. Circuit-Guided Adaptation on ARC-AGI-1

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
