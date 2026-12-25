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
