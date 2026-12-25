# Circuit-HyperNet: Learning to Generate Weight Updates from Model Circuits

[Junqi Zhang](mailto:zjq91573@gmail.com)¹   [Jie Fu](mailto:jie.fu@iquestlab.com)²†

¹Peking University ²IQuest Research. Correspondence to: †Jie Fu &lt;[jie.fu@iquestlab.com](mailto:jie.fu@iquestlab.com)&gt;.

*Preprint. December 21, 2026.*

## Abstract

Circuit-based Reasoning Verification (CRV) uses a model’s internal computation to assess whether a reasoning step is correct. Can the same information help generate weight updates that improve the model’s answer? We introduce Circuit-HyperNet (C-HyperNet). A frozen base model first attempts a problem. We extract a local attribution graph, or circuit, from this computation. A hypernetwork uses the query and a summary of the circuit to generate a temporary low-rank weight update for a second attempt. It learns from reference answers without annotations of what went wrong. On four atomic Lean proof tasks, C-HyperNet achieves 71.14% first-tactic accuracy, compared with 68.78% for a query-only hypernetwork and 44.50% for the frozen base model. On new combinations, the hypernetworks trained on atomic tasks alone score 6.50% (C-HyperNet) and 2.60% (query-only). When we train on four composition families and hold out the fifth in turn, these scores rise to 13.39% and 7.28%, respectively. Probes and feature ablations suggest that circuits provide clues about familiar operations that the hypernetwork may use to help the base model combine them. On ARC-AGI-1, test-time fine-tuning achieves 47.625% exact@2 with C-HyperNet initialization and 42.625% with standard initialization. Across four tasks, mean selectivity was higher for base-model features selected with HyperNet than for those selected directly.

---

## 1. Introduction

A hypernetwork (HyperNet) learns to generate the parameters of another neural network ([Ha et al., 2017](https://openreview.net/forum?id=rkpACe1lx)). What information should guide it when adapting a model to a new problem? Text-to-LoRA generates an adapter from a natural-language description of a task ([Charakorn et al., 2025](https://proceedings.mlr.press/v267/charakorn25a.html)). For a single question, [Khan et al. (2026)](https://arxiv.org/html/2610.01934v1#S3.SS1) generate a weight update from the hidden states that a frozen language model produces while encoding the question.

Once the model attempts an answer, we have another source of information. We can examine which features were active as the model generated each token and estimate how they contributed to its predictions. Can the computation behind a first attempt help a hypernetwork generate a weight update that improves the second?

A local attribution graph, which we call a *circuit*, estimates how internal features contribute to one another and to a particular output ([Ameisen et al., 2025](https://transformer-circuits.pub/2025/attribution-graphs/methods.html)). In Circuit-based Reasoning Verification (CRV), [Zhao et al. (2026)](https://proceedings.iclr.cc/paper_files/paper/2026/hash/c7b5a35ea98b62512a869c19ea7b03cb-Abstract-Conference.html) trained a classifier on attribution graph features to predict whether each reasoning step was correct. In two arithmetic examples, they also corrected errors by intervening on individual transcoder features. We ask whether a hypernetwork can learn to generate corrections across problems.

![From diagnosis to learned updates](https://hitzjq.github.io/Circuit-HyperNet-Blog/assets/circuit_story_en.svg)

*Figure 1. Three settings for model correction. An agent can target a recurring failure (top). Other errors lack a clear pattern (middle). C-HyperNet learns from correct answers to generate a temporary weight update from a query and its circuit (bottom).*

One way to correct an error is to trace its cause. In a study of Weight-Space Programming (WSP), an agent investigated why Qwen3.5-0.8B repeatedly generated the same reasoning steps and tested weight edits to reduce the repetition ([Takehi et al., 2026](https://rikiyat.github.io/blog/weight-space-programming/)). An agent can also discover a recurring failure itself. In a multimodal safety study, the agent generated diagnostic examples, identified patterns of unsafe behavior, and tested edits ([Yousaf et al., 2026](https://amrit-singh-bedi.github.io/blog-safety-alignment.html)).

For many ordinary mistakes, we can tell that the answer is wrong without seeing a clear pattern across failures. A reference answer still provides a training signal. We use it to teach a hypernetwork how to turn the model’s first computation into a weight update, without asking for a diagnosis of each error (Figure 1). Learning an update rule across problems follows the emphasis on learning from experience in *The Bitter Lesson* ([Sutton, 2019](https://www.cs.utexas.edu/~eunsol/courses/data/bitter_lesson.pdf)).

We call our approach **Circuit-HyperNet (C-HyperNet)**. Following CRV and [CodeCircuit](https://arxiv.org/html/2602.07080v1#S3.SS2) (He et al., 2026), we summarize the circuit from the base model’s first attempt as a fixed-length vector. HyperNet reads this vector and the original query and generates a temporary low-rank weight update ([LoRA](https://openreview.net/forum?id=nZeVKeeFYf9), Hu et al., 2022). The base model then attempts the same problem again. During training, we backpropagate the loss on the reference answer through the generated update to train HyperNet. At inference time, the model needs no feedback on whether its first answer was correct.

Why might the circuit help? For a linear layer with input $h$, a weight update $\Delta W$ changes the output by $\Delta W h$. The same update can therefore have very different effects on different problems. A summary of the features active on the first attempt may help HyperNet predict which updates will be effective on this problem.

We study three questions.

**RQ1. Do circuits help on new problems within familiar tasks?** Two Lean proofs may involve different propositions yet require the same logical operation. [Zhou et al. (2026)](https://proceedings.iclr.cc/paper_files/paper/2026/hash/7644353d580a9e027e0069d6480d971b-Abstract-Conference.html) find that tasks with similar logical structures share patterns in how their internal representations evolve. If circuits capture such patterns, HyperNet may associate them with updates that work across problems.

Across four atomic Lean tasks, C-HyperNet achieves 71.14% first-tactic accuracy, compared with 68.78% for a query-only hypernetwork. The Hidden baseline projects first-pass hidden states to the same dimension as the circuit vector and achieves 51.86%. How we represent the first attempt appears to matter.

**RQ2. Can circuits help HyperNet combine familiar skills in new ways?** A problem can be unfamiliar as a whole while eliciting familiar patterns of computation. For example, given $P$ and $Q$, a proof of $(P\land Q)\lor R$ can first construct $P\land Q$ and then introduce the disjunction. Even a failed attempt may retain traces of both operations. These traces could link the new problem to atomic tasks the hypernetwork has already seen. They could also link different combinations that share an operation.

With both hypernetworks trained on atomic tasks alone, C-HyperNet scores 6.50% on compositional problems and Query-only scores 2.60%. When we train on four composition families and test on the fifth, the corresponding five-fold means are 13.39% and 7.28%. We use probes and feature ablations to examine how HyperNet might help the base model combine these skills.

**RQ3. Can a hypernetwork trained to modify a model also help us understand it?** We remove candidate features from the circuit and measure how task-specific features in C-HyperNet respond. We use these responses to help select nodes for ablation in the original base model. Across four atomic tasks, the estimated mean ratio of target accuracy loss to changes on the other tasks rises from 3.62 for direct selection to 5.04 with C-HyperNet’s help.

---

## 2. Method

![Two passes through the same base model](https://hitzjq.github.io/Circuit-HyperNet-Blog/assets/method_overview.png)

*Figure 2. Two passes through the same base model. HyperNet reads the query and a summary of the first pass to generate a temporary LoRA adapter for the second. The dimensions shown are for Lean.*

For each query $x$, C-HyperNet runs the same base model $f_\theta$ twice (Figure 2). We trace the computation behind the first response and summarize its local attribution graph $C_x$ as a circuit vector. A hypernetwork $H_\phi$ takes the query and the preprocessed vector $\tilde c(x)$ as inputs and generates low-rank factors for a temporary weight update ([LoRA](https://openreview.net/forum?id=nZeVKeeFYf9), Hu et al., 2022). In direct inference,

$$
\hat y^{(1)}(x) = \operatorname{Generate}(f_\theta,x), \tag{1}
$$

$$
\Delta(x) = \operatorname{LoRA}\!\left(H_\phi(x,\tilde c(x))\right), \tag{2}
$$

$$
\hat y^{(2)}(x) = \operatorname{Generate}(f_{\theta;\Delta(x)},x). \tag{3}
$$

Here $\Delta(x)=\{\Delta W_m(x):m\in\mathcal I\}$ updates the selected linear layers $\mathcal I$ for this query only. The second pass uses the original prompt. The first answer influences it only through the circuit vector. Neither pass requires a reference answer or a verdict on the first attempt.

### 2.1. From the first answer to a circuit vector

We construct a local attribution graph to estimate which features contributed to the first answer ([Ameisen et al., 2025](https://transformer-circuits.pub/2025/attribution-graphs/methods.html)). For Lean, the attribution target is the log probability of the tokens the model generated,

$$
s_\theta(x,\hat y^{(1)}) =\sum_{t=1}^{|\hat y^{(1)}|} \log p_\theta\!\left(\hat y^{(1)}_t\mid x,\hat y^{(1)}_{<t}\right). \tag{4}
$$

A frozen sparse [transcoder](https://proceedings.neurips.cc/paper_files/paper/2024/hash/2b8f4db0464cc5b6e9d5e6bea4b9f308-Abstract-Conference.html) (Dunefsky et al., 2024) decomposes feed-forward activations into feature contributions and a reconstruction residual. The graph links features at specific layers and token positions to downstream features and the response score. We estimate signed contributions along edges and propagate influence backward from the response score to identify which paths to retain (Appendix B).

Following [CRV](https://arxiv.org/html/2510.09312v2#S3.SS2.SSS3) ([Zhao et al., 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/c7b5a35ea98b62512a869c19ea7b03cb-Abstract-Conference.html)) and [CodeCircuit](https://arxiv.org/html/2602.07080v1#S3.SS2) (He et al., 2026), we summarize graphs of different sizes as fixed-length vectors. In Lean, we record feature activity by layer, attribution flow, connectivity and token positions.

$$
c(x)=\Phi(C_x), \qquad \tilde c(x)=T(c(x)). \tag{5}
$$

In Lean, $T$ applies $\log(1+v)$ to selected nonnegative coordinates. We cache these vectors because the base model and extractor stay fixed during HyperNet training. Appendix B lists the statistics for each benchmark.

### 2.2. A parameter generator conditioned on query and circuit

In the Lean implementation, a Transformer $E_q$ encodes the query as a sequence of $n_x$ token representations, and an MLP $E_c$ maps the circuit vector $\tilde c(x)$ to a single circuit token of the same dimensionality.

Appending the circuit token gives the parameter generator $P$ a conditioning sequence of length $n_x+1$.

$$
M(x)=\big[E_q(x)_1,\ldots,E_q(x)_{n_x},E_c(\tilde c(x))\big]. \tag{6}
$$

The two encoders use distinct learned type embeddings to distinguish query tokens from the circuit token.

#### From circuit token to weight update

The parameter generator uses an architecture in the style of [HY-WU](https://arxiv.org/abs/2603.07236) (Wu et al., 2026). It maintains an array of learned parameter tokens indexed by target layer and slot. Each slot supplies part of a LoRA factor.

Within each generator block, parameter tokens first attend to their counterparts across different layers of the base model, and then to other parameter tokens within the same layer. In cross-attention, each parameter token supplies a query, while the encoded problem and circuit in $M(x)$ supply the keys and values (Figure B.1). Different parameter tokens can thus assign different weights to the same circuit token. A feed-forward network then updates each token independently.

After the final generator block, output heads project the parameter tokens into segments of LoRA factors, which are assembled into matrices $A_m(x)$ and $B_m(x)$ for each target linear layer $m\in\mathcal I$,

$$
\{A_m(x),B_m(x)\}_{m\in\mathcal I}=P(M(x))=H_\phi(x,\tilde c(x)). \tag{7}
$$

For each target linear layer $m$, the generated LoRA factors determine a problem-specific update to the frozen weight matrix $W_m$. The effective weight used in the second pass is

$$
W_m(x)=W_m+\Delta W_m(x). \tag{8}
$$

In the Lean implementation, the update is computed as

$$
\Delta W_m(x)=g\,\frac{\alpha}{r}B_m(x)A_m(x). \tag{9}
$$

Here $r$ is the LoRA rank, $\alpha/r$ is its scaling factor, and $g$ is a shared scalar controlling the update strength. Only the factors $A_m(x)$ and $B_m(x)$ are generated by HyperNet for each query. The product $B_mA_m$ has the same shape as $W_m$.

During direct inference, HyperNet generates the adapter once per query. The adapter remains fixed throughout the second pass in Equation (3) and is generated anew for the next problem. This allows the base model to adapt its weights to each problem without requiring gradient-based optimization at inference time.

In ARC test-time fine-tuning, we initialize a trainable LoRA adapter with the generated factors and subsequently fine-tune it on the task demonstrations.

![Training on Lean](https://hitzjq.github.io/Circuit-HyperNet-Blog/assets/training_protocol.png)

*Figure 3. Base-model preparation and two-stage HyperNet training on Lean. After preparation, the base model stays frozen at $\theta_{\mathrm{at}}$. We evaluate the Stage 1 HyperNet $H_{\mathrm{at}}$ on all five composition families before further training. Each of the five Stage 2 folds starts independently from $H_{\mathrm{at}}$, trains on four families with atomic replay, and holds out the fifth for evaluation.*

### 2.3. End-to-end training

For each training example, HyperNet predicts an adapter from the query and its cached circuit vector. With the adapter applied, we compute the next-token loss on the concatenated query and reference answer using teacher forcing. The reference answer provides supervision and is never an input to HyperNet. Gradients flow through the frozen base model and the generated LoRA factors to update only $\phi$, including the encoders, generator blocks and output heads.

#### Training and atomic retention

We train HyperNet in two stages on Lean (Figure 3). Following [Text-to-LoRA](https://proceedings.mlr.press/v267/charakorn25a.html) (Charakorn et al., 2025), we learn from the adapted model’s predictions. Both stages share a core objective,

$$
\mathcal L_{\mathrm{core}}=\mathcal L_{\mathrm{CE}} +\lambda_{\mathrm{pres}}\mathcal L_{\mathrm{pres}} +\lambda_\Delta\mathcal L_\Delta. \tag{10}
$$

The preservation term penalizes increases in mean token loss relative to the unadapted model on each example. The update penalty controls the mean squared entries of $\Delta W_m(x)$.

**Stage 1.** We minimize $\mathcal L_{\mathrm{core}}$ on the four atomic tasks. The resulting checkpoint $H_{\mathrm{at}}$ provides the starting point for each composition fold.

**Stage 2.** We mix atomic examples into each composition batch and use knowledge distillation to preserve earlier skills ([Li & Hoiem, 2016](https://arxiv.org/abs/1606.09282)). The teacher pairs a frozen copy of $H_{\mathrm{at}}$ with the same base model.

$$
\mathcal L_{\mathrm{composition}}=\mathcal L_{\mathrm{core}} +\lambda_{\mathrm{KD}}\mathcal L_{\mathrm{KD}}. \tag{11}
$$

The core objective covers the full batch. Distillation matches teacher and student distributions only on the response tokens of replayed atomic examples (Appendix C).

---

## 3. Main Experiments

On Lean logic proofs, we examine whether circuit information improves first-tactic accuracy on new instances of familiar atomic tasks (RQ1) and on novel combinations of familiar operations (RQ2). For RQ2, we first evaluate zero-shot transfer to all five composition families after training on atomic tasks alone. We then examine whether training on four composition families helps the model generalize to the fifth. We also extend our evaluation to ARC-AGI-1 grid reasoning, testing the generated LoRA adapters both directly and as an initialization for test-time fine-tuning (TTFT).

![Lean task families](https://hitzjq.github.io/Circuit-HyperNet-Blog/assets/lean_tasks.png)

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

![Five-fold evaluation](https://hitzjq.github.io/Circuit-HyperNet-Blog/assets/lean_eval_protocol.png)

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

---

## 4. How Does C-HyperNet Support Compositional Transfer?

In our Lean experiments, C-HyperNet achieves higher mean accuracy than Query-only on held-out combinations across all five seeds. Even when a combination is new, the circuit may still carry traces of familiar atomic operations. Can HyperNet use these traces to help the base model combine them?

We examine how C-HyperNet uses circuit information, whether representations of new combinations reveal familiar operations, and how specific HyperNet features help combine them.

### 4.1. Does Each Problem Need Its Own Circuit?

A circuit is extracted from the base model’s computation on a particular problem. However, different problems involving similar reasoning may elicit similar patterns of internal computation. If C-HyperNet exploits these shared patterns, replacing a problem’s circuit with one from the same task family may have little effect on accuracy.

We compare three interventions against the C-HyperNet checkpoints in Table 3. During compositional training, we randomly reassign circuit vectors across each batch, then restore the correct pairings at evaluation. For the two inference interventions, we keep the normally trained checkpoints fixed. We either replace each circuit vector with one from another problem in the same family or mask the circuit token entirely (Appendix E).

**Table 5.** Held-out accuracy and paired change from the matched condition (mean ± SD).

| Training | Inference | OOD (%) | Δ (pp) |
| --- | --- | ---: | ---: |
| Matched | Matched | 13.39 ± 0.39 | — |
| Batch shuffle | Matched | 7.58 ± 0.23 | −5.80 ± 0.23 |
| Matched | Within-family swap | 13.31 ± 0.40 | −0.08 ± 0.15 |
| Matched | Token masked | 12.26 ± 0.20 | −1.13 ± 0.25 |

Shuffling circuits during training lowers accuracy from 13.39% to 7.58% (Table 5). Swapping them within families at inference barely changes accuracy (13.31%). Of 25,000 answers, 106 change from correct to incorrect and 87 from incorrect to correct. Masking the circuit token reduces accuracy to 12.26%, a drop of 1.13 percentage points.

The contrast between swapping and masking circuits suggests that C-HyperNet may exploit computational patterns shared across problems within the same family. If these patterns reflect individual atomic operations, problems from different composition families may also elicit similar patterns whenever they share an operation. We therefore ask whether these operations can be identified in the circuit representations of compositional problems.

### 4.2. Can We Identify Familiar Operations in New Combinations?

After atomic training, we freeze C-HyperNet and probe its circuit and query encodings separately before fusion. We also probe the base model’s final query states. We train each attention probe only on atomic examples of AND, OR-L, OR-R, and ID.

On 2,500 composition problems (500 per family), we rank AND, OR-L, and OR-R. A ranking succeeds if every relevant operation scores strictly above every irrelevant one (Appendix D).

**Table 6.** Probe ranking success (%) on composition problems by family and input representation.

| Family | Base | HN Circuit | HN Query |
| --- | ---: | ---: | ---: |
| And-Or | 7.20 | 33.20 | 49.00 |
| Or-And | 9.40 | 23.00 | 16.40 |
| And-Or-And | 12.20 | 29.60 | 34.60 |
| Nested AND | 30.40 | 55.20 | 93.40 |
| Nested OR | 60.60 | 65.40 | 60.60 |
| **Overall** | **23.96** | **41.28** | **50.80** |

The circuit probe outperforms the base probe in all five families, while C-HyperNet’s query probe scores highest overall (Table 6). The rankings do not capture operation order. We next test whether HyperNet helps the base model combine these operations.

### 4.3. How Does HyperNet Help the Base Model Combine Atomic Operations?

If a group of HyperNet features supports a particular way of combining familiar operations, removing it should impair that combination while largely sparing the individual operations and other ways of combining them.

**Identifying candidate features.** After atomic training, we hold out And-Or in one experiment and Nested OR in another. In each case, we continue training C-HyperNet and Query-only on the other four composition families. We fit sparse autoencoders (SAEs) to intermediate activations during LoRA generation ([Bricken et al., 2023](https://transformer-circuits.pub/2023/monosemantic-features/) and [Cunningham et al., 2023](https://arxiv.org/abs/2309.08600)). We call an SAE feature at a particular location a *node*.

For each held-out family, we rank SAE features separately in each model and select equal-sized groups for ablation (Appendix D). With weights frozen, we subtract the selected features’ decoded contributions from HyperNet’s activations during LoRA generation. We ablate the same group across all nine tasks and score the adapted base model’s first tactic.

**How selective is the effect?** We select feature groups on development data and pool the two test suites per seed. We define selectivity as

$$
S = D_{\mathrm{target}} - \max(D_{\mathrm{atomic}}, D_{\mathrm{seen}}, 0),
$$

where $D$ denotes the relative drop in accuracy.

**Table 7.** Feature ablation. Arrows show mean relative changes in accuracy. We report per-target selectivity as mean ± SD.

| | Target (%) | Relative change (%) | | | Selectivity |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Generator** | **Before → after** | **Target** | **Atomic** | **Seen** | **(pp)** |
| *And-Or held out* | | | | | |
| C-HyperNet | 42.36 → 15.34 | ↓63.78 | ↓0.17 | ↓0.47 | **63.29 ± 2.98** |
| Query-only | 13.22 → 6.86 | ↓47.30 | ↓6.12 | ↓53.79 | −6.50 ± 10.07 |
| *Nested OR held out* | | | | | |
| C-HyperNet | 24.46 → 16.54 | ↓32.42 | ↑4.51 | ↓6.40 | **26.02 ± 2.01** |
| Query-only | 22.32 → 4.06 | ↓81.90 | ↑4.35 | ↓59.04 | 22.87 ± 4.92 |
| *Mean selectivity across both targets (pp)* | | | | | |
| C-HyperNet | | | | | **44.66** |
| Query-only | | | | | 8.18 |

C-HyperNet exhibits higher average selectivity than Query-only, with most of the difference coming from And-Or (Table 7). Ablating C-HyperNet features reduces And-Or accuracy by 63.78% but seen-composition accuracy by only 0.47%. In Query-only, the loss on seen compositions (53.79%) exceeds that on And-Or (47.30%). On Nested OR, the two models have similar selectivity despite a larger target loss in Query-only (Table 10).

#### Can the models combine operations they can perform individually?

We use 500 matched And-Or triplets excluded from feature selection. A and B test AND and OR-L separately. In C, the model must pass the proof constructed in A to the constructor used in B.

| Task | Given | Goal | Both models before ablation |
| --- | --- | --- | --- |
| A | f : p, g : q | p ∧ q | `exact And.intro f g` |
| B | f : p | p ∨ r | `exact Or.inl f` |
| C | f : p, g : q | (p ∧ q) ∨ r | `exact Or.inl (And.intro f g)` |

Before ablation, both models solve A and B on 217 of the 500 triplets. On those same triplets, C-HyperNet solves C in 147 cases (67.74%) and Query-only in 41 (18.89%). Even when both models can perform the individual operations, C-HyperNet combines them more often.

#### Where does the nested proof break?

After ablation, both models still solve A and B in this example. Both now fail on C, but in different ways.

| Model | First tactic on C after ablation |
| --- | --- |
| C-HyperNet | `exact And.intro (And.intro f g)` |
| Query-only | `exact And.intro f g) g` |

When only C becomes incorrect (Table 8), C-HyperNet usually preserves the inner proof but writes the wrong outer constructor (104/139). Query-only usually produces a single AND with an unmatched closing parenthesis (23/30).

**Table 8.** Error patterns on triplets where both atomic tasks remain correct but the composition becomes incorrect after ablation. Percentages use each model’s own set of errors.

| Error pattern | C-HyperNet | Query-only |
| --- | ---: | ---: |
| Intact inner, wrong outer | **104/139 (74.82%)** | 0/30 (0%) |
| Single AND, stray parenthesis | 27/139 (19.42%) | **23/30 (76.67%)** |
| Malformed prefix | 4/139 (2.88%) | 2/30 (6.67%) |
| Other | 4/139 (2.88%) | 5/30 (16.67%) |

The same contrast holds on the 17 triplets common to both models’ error sets in Table 8. C-HyperNet keeps the inner proof under a wrong outer constructor in 14 cases. Query-only produces a single AND with a stray closing parenthesis in 12.

#### Can a Circuit-Conditioned HyperNet Compose Atomic Skills?

Even when both models solve AND and OR-L separately, C-HyperNet combines them more often. Its feature ablations are more selective on average, especially on And-Or, where ablation often disrupts the outer constructor while leaving the inner proof intact.

We hypothesize that HyperNet combines circuit patterns associated with two familiar operations to generate a weight update for a new problem. How individual circuit features shape this update remains open.

---

## 5. Can HyperNet Help Locate Functional Nodes in the Base Model?

Section 4.3 examined which features inside C-HyperNet help the base model combine atomic skills. We now ask whether C-HyperNet can help us locate the nodes that support a particular skill in the base model itself.

Consider OR-R and OR-L. Both introduce a disjunction, but they use different premises. Ablating a group of nodes might disrupt both tasks equally. To locate nodes specific to OR-R, we want the ablation to impair OR-R while largely preserving OR-L and the other atomic tasks.

### 5.1. How HyperNet Assists Feature Selection

We target AND, OR-L, OR-R, and ID (direct premise citation) in turn. *Direct* uses attribution and ablation in the base model to rank candidate features. *Joint* also asks how removing each candidate from the circuit affects task-specific features in C-HyperNet (Figure 6).

*Identify task features in HyperNet.* We freeze C-HyperNet after atomic training and use a sparse autoencoder to decompose its activations during LoRA generation. On development problems, we use attribution to find candidate groups, ablate their decoded contributions, and regenerate the LoRA. We fix a group $S$ whose removal preferentially impairs the target task. We call its activations the *task readout*.

*Trace the response to a circuit edit.* Each candidate $f$ is a transcoder feature in a base-model MLP. We remove all occurrences of $f$ and their incident edges from a copy of the circuit. We recompute the circuit vector and run C-HyperNet again with the same query. Joint favors candidates whose removal changes the task readout more on the target than on the other three tasks. We normalize the changes to account for differences in activation scale.

*Test the selected groups in the base model.* For each target, we fix two equally sized groups on development data. We then ablate each group separately in the original base model without LoRA. Both methods use the same fresh problems, 100 per atomic task, with a separate set for each target.

![HyperNet-assisted feature selection](https://hitzjq.github.io/Circuit-HyperNet-Blog/assets/hypernet_assisted_localization.png)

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

---

## 6. Related Work

### 6.1. What Guides Parameter Generation?

Hypernetworks generate parameters for other networks ([Ha et al., 2017](https://openreview.net/forum?id=rkpACe1lx)). Methods for adaptation differ in what they tell the generator about the task and the target model.

[HyperTuning](https://arxiv.org/abs/2211.12485) (Phang et al., 2023) and [HINT](https://aclanthology.org/2023.acl-long.631/) (Ivison et al., 2023) generate adaptation parameters from demonstrations or instructions. [Text-to-LoRA](https://proceedings.mlr.press/v267/charakorn25a.html) (Charakorn et al., 2025) maps a task description to a LoRA adapter in one forward pass. [HY-WU](https://arxiv.org/abs/2603.07236) (Wu et al., 2026) generates a separate weight update for each image editing request.

Weight-space learning ([Han et al., 2026](https://arxiv.org/abs/2603.10090)) also includes predicting initial weights from architecture graphs ([LoGAH](https://arxiv.org/abs/2405.16287), Zhou et al., 2024) and generating parameter blocks by recurrent diffusion ([RPG](https://arxiv.org/abs/2501.11587), Wang et al., 2025a). For adaptation, [LoFA](https://arxiv.org/html/2512.08785v1#S3.SS3) (Hao et al., 2026) and [Prompt2Effect](https://arxiv.org/html/2606.13971v3#S3.SS2) (Yang et al., 2026) condition the generator on both the task description and the base model’s weights. In a frozen model the weights stay fixed across queries, yet the features that contribute to each answer can change.

To encode context in a LoRA adapter, [Doc-to-LoRA](https://arxiv.org/abs/2602.15902) (Charakorn et al., 2026) uses layerwise activations and [SHINE](https://arxiv.org/abs/2602.06358) (Liu et al., 2026) uses layerwise memory states. [Khan et al. (2026)](https://arxiv.org/abs/2610.01934) use query hidden states to predict LoRA factors and distributions over updates.

The form of a representation can affect how readily a downstream model can use it ([Xu et al., 2020](https://arxiv.org/abs/2002.10689), [Ustaomeroglu & Qu, 2026](https://arxiv.org/abs/2605.09294)). C-HyperNet summarizes active features and their estimated contributions to the first answer. Section 3 compares this circuit vector with an equally sized projection of hidden states from the same attempt.

### 6.2. Weight-Space Programming and Learned Updates

In the study by [Takehi et al. (2026)](https://rikiyat.github.io/blog/weight-space-programming/), a Weight-Space Programming (WSP) agent [tested weight edits](https://raw.githubusercontent.com/RikiyaT/lm_understand-logs/main/exp8_math/runs/p50c/turns/t001/prompt.txt) on practice problems and found one that reduced repetitive reasoning in Qwen. In a multimodal study, [Yousaf et al. (2026)](https://amrit-singh-bedi.github.io/blog-safety-alignment.html) also let the agent generate test cases to discover recurring failures.

[Interpretable Weight-Space Programming](https://arxiv.org/html/2611.18114v1#S6) (iWSP, Mehta et al., 2026) uses an agent to construct networks whose computation can be inspected. In one [example](https://arxiv.org/html/2611.18114v1#S2), the agent starts from a task specification and uses evaluation feedback to write [code that constructs a small Transformer’s weights](https://github.com/csinva/weight-space-programming-autoresearch/blob/main/experiments/runs/opus55/gcd-three-digits-opus55-s2/program.md). The construction makes it possible to trace how the network implements the algorithm.

**What carries over to a new problem?** The Qwen model reuses one edit across questions. C-HyperNet learns a rule for generating a new edit for each question. Training uses the loss on the reference answer even when the model’s explanation gives little indication of the error’s cause ([Turpin et al., 2023](https://arxiv.org/abs/2305.04388), [Lanham et al., 2023](https://arxiv.org/abs/2307.13702)). This flexibility requires tracing the first attempt on each new problem. Our Lean experiments compare hypernetwork inputs. A direct comparison with a WSP agent remains open.

Muhan Zhang’s [5Y View](https://elsewhere.news/en/5ycapital/astra5y-view) ([original post](https://mp.weixin.qq.com/s/Idwm4ab-leLJc5sWHIijEQ)) discusses writing information into weights for use after the source context is removed. Our adapter applies only to the current problem.

### 6.3. Circuit-Based Verification and Adaptation

[CRV](https://arxiv.org/html/2510.09312v2#S3.SS2) ([Zhao et al., 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/c7b5a35ea98b62512a869c19ea7b03cb-Abstract-Conference.html)) and [CodeCircuit](https://arxiv.org/html/2602.07080v1#S3) (He et al., 2026) summarize attribution graphs to predict the correctness of reasoning steps and generated code, respectively. On Python code, [He et al. (2026, Table 1)](https://arxiv.org/html/2602.07080v1#S4) report an AUROC of 79.89 for a classifier using graph statistics and 51.25 for maximum token probability. Both studies also correct some errors by intervening on local feature activations ([CRV, §4.4](https://arxiv.org/html/2510.09312v2#S4.SS4), [CodeCircuit, §4.4](https://arxiv.org/html/2602.07080v1#S4.SS4)).

Circuit analysis can also inform weight updates. [Wang et al. (2025b)](https://proceedings.mlr.press/v267/wang25ak.html) use it to guide the allocation of LoRA capacity across layers. C-HyperNet learns to generate the updates themselves. Following CRV and CodeCircuit, we summarize the attribution graph ([Ameisen et al., 2025](https://transformer-circuits.pub/2025/attribution-graphs/methods.html)) as a vector. The hypernetwork takes this vector and the query as input and predicts low-rank updates for multiple layers. The loss on the second attempt trains the generator directly, without labels for individual reasoning steps.

[Sheng and Fu (2026)](https://arxiv.org/html/2607.18921v3#S3.SS1) show that conclusions about circuits depend on what is extracted and how it is compared. We probe for familiar operations in new combinations (Section 4.2) and separately test how ablating HyperNet features affects composition (Section 4.3). In Section 5, we use C-HyperNet’s responses to circuit edits to locate task-specific features in the base model.

### 6.4. Looped Transformers and Test-Time Adaptation

Looped Transformers carry hidden states from one iteration to the next and repeatedly apply a shared set of weights ([Saunshi et al., 2025](https://arxiv.org/abs/2502.17416), [Zhu et al., 2025](https://arxiv.org/abs/2510.25741)). On multi-hop problems, later iterations can use entities retrieved earlier ([Kohli et al., 2026](https://arxiv.org/html/2604.07822v2#A5)). In a traversal task, [Liang et al. (2026)](https://arxiv.org/html/2609.33144v1#S4.SS3) find that answer supervision alone can teach a looped model to track which relations it has already used. Earlier errors can also [persist across iterations](https://arxiv.org/html/2609.33144v1#S5).

C-HyperNet also uses an earlier computation to guide a later one. The information passes through the circuit vector and changes the effective weights for the second attempt. Tracing the first response adds computation. Comparing the two approaches at equal inference cost remains an open question.

Test-time training adjusts parameters by taking gradient steps on examples available at inference time ([Akyürek et al., 2025](https://arxiv.org/abs/2411.07279)). C-HyperNet generates an adapter in one forward pass of the hypernetwork. On ARC-AGI-1 we test the generated adapter directly and as an initialization for further gradient updates on the task’s examples (Table 4).

### 6.5. Compositional Generalization

SCAN tests whether familiar operations transfer to new combinations of navigation commands ([Lake and Baroni, 2018](https://proceedings.mlr.press/v80/lake18a.html)). CFQ varies the distribution of compounds while keeping the distributions of their constituent atoms similar ([Keysers et al., 2020](https://arxiv.org/abs/1912.09713)). In a synthetic setting, [Yuan et al. (2025)](https://arxiv.org/abs/2509.25123) show that reinforcement learning can combine previously learned string transformations and transfer to harder combinations. [Zhang et al. (2025)](https://arxiv.org/abs/2512.07783) vary pre-training, mid-training and reinforcement learning to distinguish compositional and contextual generalization.

In Lean, a new combination can require using a proof of a conjunction as an argument to disjunction introduction (Figure 4). We first test whether the generator can combine operations it has seen only in isolation. We then ask whether training on four other composition families helps it transfer to a held-out family (Figure 5).

---

## 7. Discussion and Limitations

C-HyperNet can learn to improve the base model’s answers without being told what went wrong. Using reference answers as supervision, it learns to generate a temporary weight update from the query and the circuit of the first attempt. Swapping circuits within a task family had little effect on overall accuracy, suggesting that C-HyperNet may rely on computational patterns shared across related problems.

Our probe found clues about familiar operations in the circuit encoding. We hypothesize that C-HyperNet uses these clues to generate updates that help the base model combine skills it already has. On And-Or problems where both models correctly performed AND and OR-L separately, C-HyperNet combined them successfully more often than Query-only. Feature ablations further suggest that some features in C-HyperNet contribute specifically to composition, as removing them can disrupt the combined proof while preserving both atomic skills.

Learning to modify a model may also help us understand it. C-HyperNet learned to generate weight updates without labels identifying which base-model features support each task. Yet its response to circuit edits helped us select features whose ablation had more task-specific effects. A comparison using the same selection rule for both methods would clarify how much the readout contributes.

#### Limitations and next steps

It remains unclear how C-HyperNet translates individual circuit features into weight updates that support skill composition. Our Lean evaluation covers only the first tactic, so we still need to test whether these gains extend to complete proofs and more complex reasoning tasks. Extracting a circuit for each problem also adds to inference cost.

#### Use of AI assistants

We used AI coding and writing assistants to help write scripts for experiments and data analysis, prepare figures, and draft and edit the manuscript. The authors directed the research design and take full responsibility for the content.

#### Impact statement

This work investigates how a model’s internal computation can inform temporary weight updates and help researchers identify features that affect its behavior. The reported evaluations concern first tactics and puzzle grids. An incorrect proof step can still follow a correct opening, and a candidate feature that matters on one set of tasks can also affect others. These limitations matter if generated updates or feature rankings are used to make decisions about the reliability of a model.

[Code](https://github.com/Veri-Safe/circuit-hypernet) · [Download PDF](https://hitzjq.github.io/Circuit-HyperNet-Blog/Circuit-HyperNet.pdf) · [DOI 10.5281/zenodo.25627093](https://doi.org/10.5281/zenodo.25627093)

---

## References

- Akyürek, E., Damani, M., Zweiger, A., Qiu, L., Guo, H., Pari, J., Kim, Y., and Andreas, J. [The Surprising Effectiveness of Test-Time Training for Few-Shot Learning](https://arxiv.org/abs/2411.07279). In *ICML*, 2025.
- Ameisen, E., Lindsey, J., Pearce, A., Gurnee, W., Turner, N. L., Chen, B., Citro, C., Abrahams, D., Carter, S., Hosmer, B., Marcus, J., Sklar, M., Templeton, A., Bricken, T., McDougall, C., Cunningham, H., Henighan, T., Jermyn, A., Jones, A., Persic, A., Qi, Z., Ben Thompson, T., Zimmerman, S., Rivoire, K., Conerly, T., Olah, C., and Batson, J. [Circuit Tracing: Revealing Computational Graphs in Language Models](https://transformer-circuits.pub/2025/attribution-graphs/methods.html). *Transformer Circuits Thread*, 2025.
- Belinkov, Y. [Probing Classifiers: Promises, Shortcomings, and Advances](https://aclanthology.org/2022.cl-1.7/). *Computational Linguistics*, 2022.
- Bricken, T. et al. [Towards Monosemanticity: Decomposing Language Models With Dictionary Learning](https://transformer-circuits.pub/2023/monosemantic-features/). *Transformer Circuits Thread*, 2023.
- Charakorn, R., Cetin, E., Tang, Y., and Lange, R. T. [Text-to-LoRA: Instant Transformer Adaption](https://proceedings.mlr.press/v267/charakorn25a.html). In *ICML*, 2025.
- Charakorn, R., Cetin, E., Uesaka, S., and Lange, R. T. [Doc-to-LoRA: Learning to Instantly Internalize Contexts](https://arxiv.org/abs/2602.15902). arXiv:2602.15902, 2026.
- Chollet, F. [On the Measure of Intelligence](https://arxiv.org/abs/1911.01547). arXiv:1911.01547, 2019.
- Cunningham, H., Ewart, A., Riggs, L., Huben, R., and Sharkey, L. [Sparse Autoencoders Find Highly Interpretable Features in Language Models](https://arxiv.org/abs/2309.08600). arXiv:2309.08600, 2023.
- de Moura, L. and Ullrich, S. [The Lean 4 Theorem Prover and Programming Language](https://doi.org/10.1007/978-3-030-79876-5_37). In *CADE*, 2021.
- Dunefsky, J., Chlenski, P., and Nanda, N. [Transcoders Find Interpretable LLM Feature Circuits](https://proceedings.neurips.cc/paper_files/paper/2024/hash/2b8f4db0464cc5b6e9d5e6bea4b9f308-Abstract-Conference.html). In *NeurIPS*, 2024.
- Dziri, N. et al. [Faith and Fate: Limits of Transformers on Compositionality](https://arxiv.org/abs/2305.18654). In *NeurIPS*, 2023.
- Ha, D., Dai, A. M., and Le, Q. V. [HyperNetworks](https://openreview.net/forum?id=rkpACe1lx). In *ICLR*, 2017.
- Han, X., Wang, Z., Zhao, B., Zhang, B., Li, J., Borth, D., Yu, R., Maron, H., Ye, Y., Yin, L., and Neri, F. [A survey of weight space learning: Understanding, representation, and generation](https://arxiv.org/abs/2603.10090). arXiv:2603.10090, 2026.
- Hao, Y., Xu, M., Ye, C., Qin, J., Lu, S., Qin, Y., and Han, X. [LoFA: Learning to Predict Personalized Priors for Fast Adaptation of Visual Generative Models](https://arxiv.org/abs/2512.08785). In *CVPR*, 2026.
- Hase, P., Bansal, M., Kim, B., and Ghandeharioun, A. [Does Localization Inform Editing? Surprising Differences in Causality-Based Localization vs. Knowledge Editing in Language Models](https://arxiv.org/abs/2301.04213). In *NeurIPS*, 2023.
- He, Y., Zhao, Z., Zhou, K., Dai, B., Fu, J., and Yang, Y. [CodeCircuit: Toward Inferring LLM-Generated Code Correctness via Attribution Graphs](https://arxiv.org/abs/2602.07080). arXiv:2602.07080, 2026.
- Hodel, M. [Addressing the Abstraction and Reasoning Corpus via Procedural Example Generation](https://arxiv.org/abs/2404.07353). arXiv:2404.07353, 2024. [RE-ARC repository](https://github.com/michaelhodel/re-arc).
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., and Chen, W. [LoRA: Low-Rank Adaptation of Large Language Models](https://openreview.net/forum?id=nZeVKeeFYf9). In *ICLR*, 2022.
- Ivison, H., Bhagia, A., Wang, Y., Hajishirzi, H., and Peters, M. E. [HINT: Hypernetwork Instruction Tuning for Efficient Zero- & Few-Shot Generalisation](https://aclanthology.org/2023.acl-long.631/). In *ACL*, 2023.
- Keysers, D., Schärli, N., Scales, N., Buisman, H., Furrer, D., Kashubin, S., Momchev, N., Sinopalnikov, D., Stafiniak, L., Tihon, T., Tsarkov, D., Wang, X., van Zee, M., and Bousquet, O. [Measuring compositional generalization: A comprehensive method on realistic data](https://arxiv.org/abs/1912.09713). In *ICLR*, 2020.
- Khan, A. A., Ramji, K., Naseem, T., Anwar, A., and Astudillo, R. F. [Learning to Predict Distributions over Weight Updates for Test-Time Adaptation](https://arxiv.org/abs/2610.01934). arXiv:2610.01934, 2026.
- Kohli, H., Parthasarathy, S., Sun, H., and Yao, Y. [Loop, Think, & Generalize: Implicit Reasoning in Recurrent-Depth Transformers](https://arxiv.org/abs/2604.07822). In *COLM*, 2026.
- Lake, B. and Baroni, M. [Generalization without systematicity: On the compositional skills of sequence-to-sequence recurrent networks](https://proceedings.mlr.press/v80/lake18a.html). In Dy, J. and Krause, A. (eds.), *ICML*, volume 80 of *Proceedings of Machine Learning Research*, pp. 2873–2882. PMLR, 2018.
- Lanham, T. et al. [Measuring Faithfulness in Chain-of-Thought Reasoning](https://arxiv.org/abs/2307.13702). arXiv:2307.13702, 2023.
- Li, Z. and Hoiem, D. [Learning without Forgetting](https://arxiv.org/abs/1606.09282). In *ECCV*, 2016.
- Liang, J., Jin, X., and Pan, L. [Beyond the Training Horizon: Mechanisms and Limits of Length Generalization in Looped Transformers](https://arxiv.org/abs/2609.33144). arXiv:2609.33144, 2026.
- Liu, Y., Wang, X., Mao, Y., Gelberg, Y., Maron, H., and Zhang, M. [SHINE: A scalable in-context hypernetwork for mapping context to LoRA in a single pass](https://proceedings.mlr.press/v306/liu26ek.html). In *ICML*, 2026.
- Marks, S. et al. [Sparse Feature Circuits: Discovering and Editing Interpretable Causal Graphs in Language Models](https://arxiv.org/abs/2403.19647). In *ICLR*, 2025.
- Mehta, Y., Singh, C., Xu, W., Antonello, R. J., Flinker, A., Mesgarani, N., Bonner, M. F., Jojic, N., and Gao, J. [Interpretable Weight-Space Programming Builds Transparent Transformers and Brain Encoding Models (iWSP)](https://arxiv.org/abs/2611.18114). arXiv:2611.18114, 2026.
- Phang, J., Mao, Y., He, P., and Chen, W. [HyperTuning: Toward Adapting Large Language Models without Back-propagation](https://arxiv.org/abs/2211.12485). In *ICML*, 2023.
- Press, O., Zhang, M., Min, S., Schmidt, L., Smith, N. A., and Lewis, M. [Measuring and Narrowing the Compositionality Gap in Language Models](https://arxiv.org/abs/2210.03350). In *EMNLP*, 2023.
- Saunshi, N., Dikkala, N., Li, Z., Kumar, S., and Reddi, S. J. [Reasoning with Latent Thoughts: On the Power of Looped Transformers](https://arxiv.org/abs/2502.17416). In *ICLR*, 2025.
- Sheng, Y. and Fu, J. [Circuit Claims Depend on What Is Extracted and How It Is Compared](https://arxiv.org/html/2607.18921v3#S3.SS1). arXiv:2607.18921, 2026.
- Sorokin, I. and Puget, J.-F. [NVARC Solution to ARC-AGI-2 2025](https://github.com/1ytic/NVARC/blob/main/nvarc_2025.pdf). Technical report, NVIDIA, 2025.
- Sun, Y., Wang, X., Liu, Z., Miller, J., Efros, A. A., and Hardt, M. [Test-Time Training with Self-Supervision for Generalization under Distribution Shifts](https://arxiv.org/abs/1909.13231). In *ICML*, 2020.
- Sutton, R. S. [The Bitter Lesson](https://www.cs.utexas.edu/~eunsol/courses/data/bitter_lesson.pdf), 2019.
- Syed, A., Rager, C., and Conmy, A. [Attribution Patching Outperforms Automated Circuit Discovery](https://arxiv.org/abs/2310.10348). In *BlackboxNLP*, 2024.
- Takehi, R., Teoh, J., Zhang, A., and Khattab, O. [Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights](https://rikiyat.github.io/blog/weight-space-programming/). Research blog, 2026.
- Turpin, M., Michael, J., Perez, E., and Bowman, S. R. [Language Models Don’t Always Say What They Think: Unfaithful Explanations in Chain-of-Thought Prompting](https://arxiv.org/abs/2305.04388). In *NeurIPS*, 2023.
- Ustaomeroglu, M. and Qu, G. [Understanding, Predicting, and Steering LLM Behavior via Representational Effective Theory (RET)](https://arxiv.org/abs/2605.09294). arXiv:2605.09294, 2026.
- Wang, K., Tang, D., Zhao, W., Schürholt, K., Wang, Z., and You, Y. [Recurrent Diffusion for Large-Scale Parameter Generation](https://arxiv.org/abs/2501.11587). arXiv:2501.11587, 2025a.
- Wang, X., Hu, Y., Du, W., Cheng, R., Wang, B., and Zou, D. [Towards Understanding Fine-Tuning Mechanisms of LLMs via Circuit Analysis](https://proceedings.mlr.press/v267/wang25ak.html). In *ICML*, 2025b.
- Wu, M., Zhao, X., Wang, Z., Feng, R., Wang, Z., and Wang, K. [HY-WU (Part I): An Extensible Functional Neural Memory Framework and An Instantiation in Text-Guided Image Editing](https://arxiv.org/abs/2603.07236). arXiv:2603.07236, 2026.
- Xu, Y., Zhao, S., Song, J., Stewart, R., and Ermon, S. [A Theory of Usable Information Under Computational Constraints](https://arxiv.org/abs/2002.10689). In *ICLR*, 2020.
- Yang, A., Li, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., et al. [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388). arXiv:2505.09388, 2025.
- Yang, X., Li, Y., Qian, G. G., Skorokhodov, I., Ivanov, V., Vinella, A., Zhang, X., Wang, Y., Tulyakov, S., and Kag, A. [Prompt2Effect: Training-Free Image-to-Video Model Specialization via LoRA Generation](https://arxiv.org/abs/2606.13971). In *ECCV*, 2026.
- Yousaf, A., Singh, U., Singh, J., Devanathan, A. N., Garcia, G., Shah, M., and Bedi, A. S. [On the Safety Implications of Weight-Space Programming for Multimodal LLMs](https://amrit-singh-bedi.github.io/blog-safety-alignment.html). Research blog, 2026.
- Yuan, L., Chen, W., Zhang, Y., Cui, G., Wang, H., You, Z., Ding, N., Liu, Z., Sun, M., and Peng, H. [From f(x) and g(x) to f(g(x)): LLMs Learn New Skills in RL by Composing Old Ones](https://arxiv.org/abs/2509.25123). arXiv:2509.25123, 2025.
- Zhang, C., Neubig, G., and Yue, X. [On the Interplay of Pre-Training, Mid-Training, and RL on Reasoning Language Models](https://arxiv.org/abs/2512.07783). arXiv:2512.07783, 2025.
- Zhang, M. [5Y View](https://elsewhere.news/en/5ycapital/astra5y-view), n.d. On hypernetwork updates and knowledge internalization ([original WeChat post](https://mp.weixin.qq.com/s/Idwm4ab-leLJc5sWHIijEQ)).
- Zhao, Z., Koishekenov, Y., Yang, X., Murray, N., and Cancedda, N. [Verifying Chain-of-Thought Reasoning via Its Computational Graph (CRV)](https://proceedings.iclr.cc/paper_files/paper/2026/hash/c7b5a35ea98b62512a869c19ea7b03cb-Abstract-Conference.html). In *ICLR*, 2026. [2025 preprint](https://arxiv.org/abs/2510.09312).
- Zhou, X., Knyazev, B., Jolicoeur-Martineau, A., and Fu, J. [LoGAH: Predicting 774-Million-Parameter Transformers using Graph HyperNetworks with 1/100 Parameters](https://arxiv.org/abs/2405.16287). arXiv:2405.16287, 2024.
- Zhou, Y., Wang, Y., Yin, X., Zhou, S., and Zhang, A. [The Geometry of Reasoning: Flowing Logics in Representation Space](https://proceedings.iclr.cc/paper_files/paper/2026/hash/7644353d580a9e027e0069d6480d971b-Abstract-Conference.html). In *ICLR*, 2026.
- Zhu, R.-J. et al. [Scaling Latent Reasoning via Looped Language Models (Ouro)](https://arxiv.org/abs/2510.25741). arXiv:2510.25741, 2025.

---

## Appendices

### A. Key terms and definitions

This table collects the core terms used throughout the paper, their definitions in our setting, and where each concept is introduced or cited.

| Term | Definition | Role in this paper & reference |
| --- | --- | --- |
| **Circuit-HyperNet (C-HyperNet)** | The two-pass adaptation framework introduced here: extracts an attribution summary from the base model’s first attempt and uses a hypernetwork to generate a temporary per-query LoRA for its second attempt. | Proposed method evaluated across Lean, ARC-AGI-1, and base-model node localization; Abstract, Sections 1–7 |
| **Base model (`Base` in figures)** | The frozen target language model whose stored weights remain unchanged while per-query adaptation updates are applied at inference time. | Frozen backbone adapted per query (atomic-SFT Lean model; RE-ARC Qwen3-4B on ARC-AGI-1); Sections 1–3 |
| **Circuit (local attribution graph)** | A pruned local computational graph extracted from the base model’s initial attempt on a problem, whose nodes represent sparse features, tokens, and logits, and whose edges estimate direct feature-to-feature influence via local derivatives. | Captures the base model’s internal computation on the current query; [Ameisen et al., 2025](https://transformer-circuits.pub/2025/attribution-graphs/methods.html); Section 2.1 |
| **Circuit vector** | A fixed-length summary vector computed from a problem’s local attribution graph, aggregating statistics of feature activations, edge effects, and graph structure. | Internal-computation summary fed into HyperNet (397 dimensions in Lean; 59 dimensions in ARC-AGI-1); [Zhao et al., 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/c7b5a35ea98b62512a869c19ea7b03cb-Abstract-Conference.html); [He et al., 2026](https://arxiv.org/abs/2602.07080); Section 2.1 |
| **HyperNet (hypernetwork)** | A small auxiliary neural network that outputs adaptation parameters for another target model in a single forward pass. | Reads `(query, circuit)` and generates per-query LoRA weights for the base model; [Ha et al., 2017](https://openreview.net/forum?id=rkpACe1lx); Sections 1, 2.2 |
| **LoRA (Low-Rank Adaptation)** | A parameter-efficient adaptation format that parameterizes a weight update as a scaled low-rank product of two small matrices, A and B, added to frozen linear layers. | Per-query weight update generated by HyperNet for direct inference and TTFT warm start; [Hu et al., 2022](https://openreview.net/forum?id=nZeVKeeFYf9); Sections 2.2, 3.5 |
| **Transcoder** | A pretrained sparse dictionary module that approximates an MLP layer’s input-to-output mapping as sparse feature contributions plus a reconstruction residual. | Decomposes the base model’s feed-forward layers into sparse feature nodes for circuit extraction and node localization; [Dunefsky et al., 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/2b8f4db0464cc5b6e9d5e6bea4b9f308-Abstract-Conference.html); Sections 2.1, 5.1 |
| **SAE (Sparse Autoencoder)** | A sparse dictionary autoencoder trained to decompose a model’s intermediate activations into more interpretable features. | Decomposes HyperNet’s intermediate activations into candidate nodes for compositional ablations and task readouts; [Bricken et al., 2023](https://transformer-circuits.pub/2023/monosemantic-features/); [Cunningham et al., 2023](https://arxiv.org/abs/2309.08600); Sections 4.3 and 5.1 |
| **Compositional OOD** | Generalization to problems that combine familiar atomic operations in a task family held out from supervised adaptation. | Evaluated in Lean both after atomic training alone and after compositional training with one family held out at a time. [Press et al., 2023](https://arxiv.org/abs/2210.03350); [Dziri et al., 2023](https://arxiv.org/abs/2305.18654); [Yuan et al., 2025](https://arxiv.org/abs/2509.25123); Abstract, Sections 1, 3.3–3.4 |
| **TTFT (Test-Time Fine-Tuning)** | Updating a model’s adaptation parameters at inference time using the few input–output demonstration examples provided with a single test problem. | ARC-AGI-1 evaluation regime where HyperNet-generated LoRA serves as a warm-start initialization; [Sun et al., 2020](https://arxiv.org/abs/1909.13231); [Akyürek et al., 2025](https://arxiv.org/abs/2411.07279); Section 3.5 |
| **Functional selectivity** | The extent to which ablating a feature group affects a target task relative to other tasks. | Measured by a difference in relative accuracy drops for HyperNet features (Section 4.3) and a ratio for base-model features (Section 5.2). |
| **Weight-Space Programming (WSP / iWSP)** | Paradigms in which a language model directly inspects, edits, or constructs neural network weights to repair specific failures or build interpretable networks. | Related weight-editing and weight-synthesis paradigms contrasted with C-HyperNet’s learned rules for temporary per-query updates; [Takehi et al., 2026](https://rikiyat.github.io/blog/weight-space-programming/); [Mehta et al., 2026](https://arxiv.org/abs/2611.18114); Sections 1, 6.2 |
| **Looped Transformer (recurrent-depth Transformer)** | An architecture that repeatedly feeds the hidden state output by a shared Transformer block back into subsequent iterations under fixed weights to carry intermediate computation forward in activation space. | Related internal-computation paradigm contrasted with output-anchored attribution and per-query weight adaptation; [Saunshi et al., 2025](https://arxiv.org/abs/2502.17416); [Kohli et al., 2026](https://arxiv.org/abs/2604.07822); [Liang et al., 2026](https://arxiv.org/abs/2609.33144); Section 6.4 |

**Generator features and base-model features.** A generator feature is a component of an SAE decomposition of a HyperNet state. Removing its contribution changes the LoRA sent to the base model. A base-model feature is identified by a layer and a feature index in an MLP transcoder. In Section 5, we remove it from the circuit to measure the response in C-HyperNet. We test selected groups by ablating them in the original base model without LoRA.

### B. Implementation and descriptor coordinates

**Lean base model.** We train the base model on the four atomic tasks. The decoder-only Transformer has 414,899,712 parameters, eight layers of width 2,048, 128 attention heads per layer, and GELU feed-forward layers of width 8,192.

**Training, Validation, and Test Data.** For the atomic-stage HyperNets, checkpoint selection uses 50 validation problems from each of the four atomic families. Each composition fold draws on 1.2 million training problems from four composition families. For all five methods in Table 3, atomic replay accounts for 25% of each training batch. We select fold checkpoints by first-tactic accuracy on the same 500 validation problems per seen family (2,000 per fold). The Query-only folds share an atomically trained starting model. We tune learning rates by fold. Each suite contains 2,000 atomic and 2,500 composition problems. For each seed, the two suites together contain 4,000 atomic and 5,000 composition problems. We use the same composition problems for both zero-shot and five-fold evaluation. In the latter, each problem is evaluated in the fold that held out its family (Appendix E).

**Circuit extraction and preprocessing.** For Lean, we compute local attributions by replaying the forward pass with attention patterns and normalization scales held fixed during differentiation. The 397-dimensional vector contains 30 global statistics, 112 layerwise node statistics, 162 typed layer-flow statistics, 51 topology statistics, and 42 relative-position statistics. These summaries describe retained activity, influence, and connectivity; they do not preserve every feature identity or edge.

For a fixed set $J$ of nonnegative coordinates specified by the feature schema, preprocessing is

$$
T(c)_j=\begin{cases}\log(1+c_j),&j\in J,\\c_j,&j\notin J.\end{cases} \tag{12}
$$

This compresses the numerical range of large counts and magnitudes. It does not fit means or variances. We fix the base model, extractor, and preprocessing rule when caching vectors. During composition training, we reuse the atomic cache for replay and load composition vectors from a separate cache.

**HyperNet and adapter layout.** The query encoder has two Transformer blocks with width 1024 and a final RMSNorm. We add a learned query type embedding to each token before the first block. The circuit encoder uses a $397\rightarrow2048\rightarrow1024$ MLP with SiLU, and adds a learned circuit type embedding to its output. In Equation 6, $E_q$ and $E_c$ include these type embeddings. The circuit token is placed after the valid query tokens, and padding positions are masked in cross-attention.

![HyperNet architecture for Lean](https://hitzjq.github.io/Circuit-HyperNet-Blog/assets/hypernet_architecture.png)

*Figure B.1. HyperNet for Lean. Each learned parameter token corresponds to a layer and a slot. The two highlighted slices illustrate self-attention across layers and within a layer. In cross-attention, parameter tokens supply the queries, while the query and circuit tokens supply the keys and values. The output heads produce the LoRA factors.*

The generator has 12 blocks of width 1024. Each block applies self-attention across base-model layers, self-attention across parameter slots within each layer, cross-attention to the condition sequence, and a feed-forward network, with pre-normalization and residual connections. Its 34 parameter slots per base-model layer give 272 tokens in total. Output heads project and reshape their states into module-specific factors.

We use $r=4$ and $\alpha=8$ for four target projections in each of eight base-model layers: the joint attention input projection, the attention output projection, and two feed-forward projections. This gives 32 effective update matrices. For $W_m\in\mathbb R^{d_{\mathrm{out},m}\times d_{\mathrm{in},m}}$, $A_m\in\mathbb R^{r\times d_{\mathrm{in},m}}$ and $B_m\in\mathbb R^{d_{\mathrm{out},m}\times r}$. With frozen bias $b_m$, the adapted linear operation is $(W_m+\Delta W_m)h+b_m$. Reciprocal rescaling of the factors leaves $B_mA_m$ unchanged, so update regularization and subsequent analysis use $\Delta W_m$.

**Initialization and inference settings.** The output projection for the $B$ factors is initialized to zero, giving a zero initial update. During atomic training of C-HyperNet, $g$ increases linearly from zero to $g_{\max}=0.5$ over the first 20% of scheduled training steps. Each composition fold loads the atomic HyperNet, uses a fresh optimizer, and fixes $g$ at $g_{\max}$. Both inference passes use greedy decoding in the Lean experiments. The first response is not appended to the second-pass prompt, and the adapted response is not used for another circuit-extraction cycle. Attribution derivatives are used to construct the graph, not to optimize parameters for the test query.

**ARC-AGI-1 direct inference (Table 4).** Both generators map prompt hidden states to rank-16 LoRA updates. C-HyperNet also uses a 59-dimensional circuit vector. We use constrained greedy decoding on 16 transformed views and the original input. We invert the transformations and select the two most frequent predicted grids across the 16 transformed views. We average exact@2 over inputs within each task, then over tasks.

**ARC-AGI-1 TTFT (Table 4).** For each task, we fine-tune a rank-256 rsLoRA adapter on 128 augmented examples. Query-only and C-HyperNet initialize the adapter with a rank-16 update generated from the first test input. We explored several learning rates for C-HyperNet initialization on the public validation set.

#### Local attribution on Lean

For an edge $i\to j$, the source $z_i$ is a feature activation, a token embedding, or a scalar gate set to one that multiplies a reconstruction residual. The target $t_j$ is a downstream feature activation or the response score $s_\theta$ in Equation (4). We estimate the signed direct contribution of $i$ to $j$ as

$$
d_{i\to j}=\left\langle z_i,\nabla_{z_i}^{\mathrm{local}}t_j\right\rangle . \tag{13}
$$

For a scalar activation $a_i$, this gives $a_i\,\partial t_j/\partial a_i$. To compute the local derivative, we treat feature activations as independent sources when replaying the forward pass ([Syed et al., 2024](https://arxiv.org/abs/2310.10348), [Marks et al., 2025](https://arxiv.org/abs/2403.19647), [Ameisen et al., 2025](https://transformer-circuits.pub/2025/attribution-graphs/methods.html)).

After node selection, we assign unit mass to the response score and propagate it backward. Let $\rho_j$ denote the mass accumulated at node $j$ in this step. We distribute it over the incoming edges of $j$ in proportion to the magnitudes of their direct contributions, giving the nonnegative influence

$$
I_{i\to j}=\rho_j\, \frac{|d_{i\to j}|}{\max\!\left(10^{-10},\sum_{k\to j}|d_{k\to j}|\right)} . \tag{14}
$$

We prune edges by cumulative influence and retain both $d_{i\to j}$ and $I_{i\to j}$ for each surviving edge. An edge can therefore have high influence even when its signed contribution is negative.

#### Circuit descriptor coordinates

Coordinates are numbered from one. Each range follows the order in which the extractor writes the statistics. In Lean, error nodes represent transcoder reconstruction residuals and the root is the response endpoint.

**Lean 1–30. Global statistics.** For features, record their count, then the sum, median, 90th percentile and maximum of their activations and of their influences. For error nodes, token nodes and edges in turn, record the count and those four statistics of influence. For signed edge effects, record the sums of positive effects and negative magnitudes, the fraction of edges with positive effect, the maximum positive effect and the maximum negative magnitude. The final coordinate is root influence.

**Lean 31–142. Nodes by layer.** For each of eight layers in order, record its shares of feature count, activation and influence, then the median, 90th percentile and maximum of feature activation and of feature influence. For error nodes, record the layer’s shares of count and influence, then the median, 90th percentile and maximum of influence. Each share uses the corresponding graph total.

**Lean 143–304. Flow by route.** Sources are ordered as tokens, features by layer, then errors by layer. The first destination for each source type is the root. Token sources can also reach any feature layer, and feature or error sources can reach later feature layers, in increasing order. For each of these 81 routes, record its share of total edge influence and its sum of signed edge effects divided by the sum of their absolute values on that route.

**Lean 305–355. Topology.** For tokens, features and errors, record the fractions whose shortest directed distance to the root is 1, 2, 3, 4, at least 5, or infinite. Record the median, 90th percentile and maximum for token outdegree, feature indegree, feature outdegree and error outdegree, then root indegree. Next are the fractions of features with zero indegree, zero outdegree, outdegree above one and indegree above one, followed by the fractions of tokens and errors with outdegree above one. Record the number of weakly connected components and the longest directed path to the root. Finally, count two-edge paths and then three-edge paths by node type. For each length, the start type is token, feature or error, each internal node is a feature, and the end type is feature or root. Divide each of the six counts by the total for that length.

**Lean 356–397. Position.** Split the prompt and the generated prefix separately into early, middle and late thirds. For each third, record the shares of the region’s token count and influence, feature count, activation and influence, and error count and influence. Empty groups and fractions with zero denominators contribute zero throughout the Lean descriptor.

**ARC 1–11. Nodes and generated outputs.** In order, record the total active feature count, retained feature and error counts, mean probability and mean predictive entropy over generated target tokens, mean cumulative score over all nodes, and the sum and mean of cumulative error-node scores. Coordinates 9–11 are the mean, maximum and sample standard deviation of retained feature activations.

**ARC 12–50. Layers and edges.** Coordinates 12–47 give the retained feature count in each of the 36 layers in order. Coordinates 48–50 give the sum, mean and population standard deviation of signed edge effects. Effects on edges entering the root are divided by the number of target tokens before computing these statistics.

**ARC 51–59. Topology.** Record the edge count, directed density, number of weakly connected components, mean and maximum normalized degree centrality, mean and maximum weighted betweenness centrality, mean finite directed shortest-path cost between distinct nodes, and minimum token-to-root cost. Edge costs for betweenness and paths are $-\log(\max(q,10^{-12}))$, where $q$ is the absolute edge effect divided by the total absolute effect entering its destination, using the same root adjustment as above.

### C. Loss definitions

**Supervised objective.** Both training stages use the core loss in Equation (10). Stage 2 adds distillation as in Equation (11). For example $i$, let $z_i=[x_i;y_i]$ be the complete training sequence and $S_i$ its nonpadding next-token target positions. HyperNet generates the adapter from $x_i$ and its cached circuit vector alone. Define

$$
\ell_{it} =-\log p_{\theta;\Delta(x_i)}(z_{it}\mid z_{i,<t}), \qquad \bar\ell_i=\frac{1}{|S_i|}\sum_{t\in S_i}\ell_{it}. \tag{15}
$$

For a batch of $N$ examples, the supervised loss is

$$
\mathcal L_{\mathrm{CE}} =\frac{\sum_{i=1}^{N}\sum_{t\in S_i}\ell_{it}} {\sum_{i=1}^{N}|S_i|}. \tag{16}
$$

Both the atomic and composition stages supervise query and response positions. This full-sequence objective differs from the response-only distillation term defined below.

**Regularizers.** Let $\bar\ell_i^{\,0}$ be the frozen base model’s mean loss on the same positions. We use a per-example degradation penalty and an effective-update penalty:

$$
\mathcal L_{\mathrm{pres}} =\frac{1}{N}\sum_{i=1}^{N} \big[\bar\ell_i-\bar\ell_i^{\,0}\big]_+, \tag{17}
$$

$$
\mathcal L_{\Delta} =\frac{1}{N|\mathcal I|} \sum_{i=1}^{N}\sum_{m\in\mathcal I} \frac{\|\Delta W_m(x_i)\|_F^2} {d_{\mathrm{out},m}d_{\mathrm{in},m}}. \tag{18}
$$

Here $[u]_+=\max(u,0)$. Taking the positive part before averaging prevents loss reductions on some examples from offsetting loss increases on others. The update penalty averages the mean squared effective update over modules and examples, including the current gate and LoRA scale. It is invariant to reciprocal rescaling of $A_m$ and $B_m$.

**Atomic response distillation.** Each composition batch includes atomic replay examples. For each replayed example, the frozen Stage 1 HyperNet and the trainable Stage 2 HyperNet generate separate adapters from the same query and cached circuit vector. Applying these adapters separately to the same frozen base model with the same teacher-forced prefix $z_{i,<t}$ yields the teacher and student distributions, respectively. Let $\mathcal B_{\mathrm{at}}$ index the atomic examples in a batch, and let $R_i$ contain their response target positions after excluding padding and special tokens. With temperature $\tau$, the distillation loss is

$$
\mathcal L_{\mathrm{KD}} =\frac{\tau^2}{\sum_{i\in\mathcal B_{\mathrm{at}}}|R_i|} \sum_{i\in\mathcal B_{\mathrm{at}}}\sum_{t\in R_i} D_{\mathrm{KL}}\!\left( p_{it}^{\mathrm{teacher},\tau}\,\Vert\, p_{it}^{\mathrm{student},\tau} \right). \tag{19}
$$

The distributions are defined over the full vocabulary, with logits divided by $\tau$ before softmax. When there are no valid atomic response targets, we set $\mathcal L_{\mathrm{KD}}=0$. All replay examples receive gold-label supervision regardless of the teacher’s predictions.

The $\lambda$ coefficients are nonnegative. In Stage 2, we average cross-entropy over all target tokens in the mixed batch and both regularizers over all examples. We average the distillation loss over valid response tokens in replayed atomic examples, without further scaling by the replay fraction.

### D. Probes, feature ablations and targeted interventions

**Probe evaluation (Section 4.2).** For each Suite 1 composition problem, we remove two distractor premises and their variables, keep the goal and reference proof fixed, and recompute the circuit. We exclude ID from the ranking. AND is relevant if a conjunction appears anywhere in the goal or proof. OR-L and OR-R count only when used in the reference proof. Labels ignore order and repetition. Successful decoding alone does not establish how the generator uses this information ([Belinkov, 2022](https://aclanthology.org/2022.cl-1.7/)). See the [probe code](https://github.com/Veri-Safe/circuit-hypernet/tree/main/experiments/lean/analysis/atomic_probes) and the [counts and protocol for Table 6](https://github.com/Veri-Safe/circuit-hypernet/blob/main/experiments/lean/results/atomic_probes/REPORT.md).

**Feature selection and ablation.** For each held-out family, we use development data to select equally sized groups of task-specific SAE features in both models. We remove the selected features’ decoded contributions at all 272 slots, retain the SAE reconstruction residual, and regenerate LoRA. We pair each ablation with an unmodified run using the same batch size.

**Table 10.** Correct counts over ten test suites. Each row covers 5,000 target problems, 20,000 atomic problems and 20,000 seen compositions. Changes are post-ablation minus pre-ablation accuracy in percentage points. Group sizes match across models within each target.

| | | | Correct before → after | | | Accuracy change (pp) | | |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Held out** | **Generator** | **Features** | **Target** | **Atomic** | **Seen** | **Target** | **Atomic** | **Seen** |
| And-Or | C-HyperNet | 128 | 2118 → 767 | 15701 → 15675 | 17510 → 17427 | −27.02 | −0.13 | −0.42 |
| | Query-only | 128 | 661 → 343 | 14264 → 13391 | 14596 → 6745 | −6.36 | −4.37 | −39.26 |
| Nested OR | C-HyperNet | 8 | 1223 → 827 | 15368 → 16061 | 16402 → 15353 | −7.92 | +3.47 | −5.25 |
| | Query-only | 8 | 1116 → 203 | 15967 → 16661 | 15577 → 6380 | −18.26 | +3.47 | −45.99 |

#### And-Or proofs before and after ablation

**Paired And-Or problems.** We use 500 fixed triplets outside the feature search. Each triplet tests $p\land q$ given $p,q$, $p\lor r$ given $p$, and $(p\land q)\lor r$ given $p,q$. An initial OR-L control supplied a proof of $p\land q$ and kept the nested goal. C-HyperNet solved none of those 500 controls before ablation. We replaced only that control with the atomic OR-L problem.

**Before ablation.** In a post hoc analysis, we identify 217 triplets on which both models correctly solve A and B. We compare their performance on C within this subset.

| C-HyperNet on C | Query-only correct | Query-only incorrect | Total |
| --- | ---: | ---: | ---: |
| Correct | 38 | 109 | 147 |
| Incorrect | 3 | 67 | 70 |
| Total | 41 | 176 | 217 |

C-HyperNet achieves 67.74% accuracy on C, compared with 18.89% for Query-only, a difference of 48.85 percentage points. Among the 112 cases where the models disagree on C, C-HyperNet succeeds in 109 and Query-only in only three.

**After ablation.** Of the 216 triplets C-HyperNet initially solved in full, 214 retained both atomic answers and 139 of these lost the nested answer. The corresponding counts for Query-only are 42, 38 and 30 (Table 8).

Among the 38 triplets both models initially solved in full, both lost the nested answer in 20 cases, C-HyperNet alone in three, Query-only alone in ten and neither in five. Both retained both atomic answers on 34 triplets, including 17 of the 20 shared losses. On the original 38 triplets, the difference in nested loss rates (C-HyperNet minus Query-only) is $-18.42$ percentage points. A conservative 95% interval from simultaneous exact binomial bounds on the discordant probabilities is $[-44.13,11.40]$.

**All nested problems.** Across all 500 triplets, correct counts for AND, OR-L and And-Or change from 400, 378 and 316 to 398, 378 and 103 for C-HyperNet, and from 381, 327 and 80 to 367, 313 and 27 for Query-only. C-HyperNet loses 217 correct And-Or answers and gains four. Query-only loses 67 and gains 14. Table 11 classifies all losses regardless of the atomic answers.

**Table 11.** New errors across all 500 nested And-Or problems, regardless of atomic performance. Percentages use the number of correct-to-incorrect transitions in each column. Bold marks the most frequent pattern.

| Error pattern | C-HyperNet | Query-only |
| --- | ---: | ---: |
| Wrong outer constructor, intact inner proof | **164 (75.58%)** | 0 (0%) |
| Inner proof alone | 0 (0%) | 1 (1.49%) |
| Single AND with an unmatched closing parenthesis | 41 (18.89%) | **52 (77.61%)** |
| Malformed output prefix | 8 (3.69%) | 6 (8.96%) |
| Other errors | 4 (1.84%) | 8 (11.94%) |
| Total errors | 217 (100%) | 67 (100%) |

The dominant error pattern for each model remains nearly unchanged when we remove the requirement that both atomic problems be solved correctly.

**Classifying first tactics.** We retain the original exact-match scores. A wrong outer constructor requires a name beginning with `And.` followed by the complete parenthesized reference inner term, with both arguments in order. Extra arguments may follow. A single `And.intro` with an unmatched closing parenthesis and a malformed prefix are separate error categories. In a post hoc breakdown we also count answers that contain only `exact` followed by the correct inner proof. This occurs once in Query-only across all nested problems and never in the subset in Table 8.

#### Selecting and testing base-model features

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

### E. Lean results across five evaluation seeds

We fix the model checkpoints and average results over two suites per evaluation seed. Each seed covers 4,000 atomic problems and 5,000 composition problems. We compute means and sample standard deviations over the five unrounded seed scores.

**Table 13.** First-tactic accuracy (%) for each evaluation seed, corresponding to Tables 1–3. Panels (a) and (b) report results after atomic training. Panel (c) evaluates each composition family in the fold that excluded it from training.

| Method | 42 | 193 | 21 | 83 | 29 | Mean ± SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| *(a) Atomic tasks after atomic training* | | | | | | |
| Base | 43.98 | 46.18 | 44.40 | 45.20 | 42.75 | 44.50 ± 1.29 |
| Query-only | 69.00 | 69.85 | 69.00 | 68.60 | 67.45 | 68.78 ± 0.87 |
| Raw-weight | 65.25 | 66.53 | 64.40 | 66.18 | 65.73 | 65.62 ± 0.83 |
| Hidden | 51.73 | 53.18 | 50.80 | 52.73 | 50.85 | 51.86 ± 1.08 |
| **C-HyperNet** | 71.00 | 72.55 | 71.33 | 70.78 | 70.05 | **71.14 ± 0.92** |
| *(b) Zero-shot transfer to compositions after atomic training* | | | | | | |
| Base | 0.06 | 0.06 | 0.04 | 0.02 | 0.06 | 0.05 ± 0.02 |
| Query-only | 2.38 | 2.46 | 2.54 | 2.94 | 2.68 | 2.60 ± 0.22 |
| Raw-weight | 3.46 | 3.90 | 3.80 | 4.06 | 4.36 | 3.92 ± 0.33 |
| Hidden | 2.80 | 3.26 | 2.88 | 3.22 | 3.30 | 3.09 ± 0.23 |
| **C-HyperNet** | 6.22 | 6.28 | 6.32 | 6.46 | 7.20 | **6.50 ± 0.40** |
| *(c) Five-fold held-out transfer after compositional training* | | | | | | |
| Direct SFT | 6.36 | 6.80 | 7.50 | 7.38 | 7.66 | 7.14 ± 0.54 |
| Query-only | 7.22 | 7.26 | 6.70 | 7.36 | 7.88 | 7.28 ± 0.42 |
| Raw-weight | 9.82 | 10.56 | 9.48 | 10.34 | 10.72 | 10.18 ± 0.52 |
| Hidden | 9.30 | 9.74 | 9.50 | 9.50 | 10.46 | 9.70 ± 0.45 |
| **C-HyperNet** | 13.18 | 13.64 | 12.92 | 13.30 | 13.90 | **13.39 ± 0.39** |

**Table 14.** Accuracy on seen compositions and atomic tasks (%). We average over the five folds within each seed. Seen covers the four composition families used in each fold’s training. Δ is the paired change in atomic accuracy, computed before rounding.

| Method | Seen | Atomic before | Atomic after | Δ (pp) |
| --- | ---: | ---: | ---: | ---: |
| Direct SFT | 66.72 ± 0.75 | 44.50 ± 1.29 | 57.46 ± 1.08 | +12.96 ± 0.55 |
| Query-only | 71.81 ± 0.29 | 68.78 ± 0.87 | 79.16 ± 0.70 | +10.38 ± 0.35 |
| Raw-weight | 78.48 ± 0.38 | 65.62 ± 0.83 | 78.79 ± 0.54 | +13.18 ± 0.42 |
| Hidden | 63.89 ± 0.43 | 51.86 ± 1.08 | 63.32 ± 0.94 | +11.47 ± 0.32 |
| C-HyperNet | 80.22 ± 0.40 | 71.14 ± 0.92 | 73.92 ± 0.78 | +2.78 ± 0.51 |

**Query–circuit controls (Table 5).** The matched condition uses the same checkpoints and 25,000 held-out predictions as Table 3. At inference, a within-family swap changes 2,969 parsed first tactics, but only 193 answers switch between correct and incorrect. Masking removes the circuit token from cross-attention.
