## 2. Method

![Two passes through the same base model](assets/method_overview.png)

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

![Training on Lean](assets/training_protocol.png)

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
