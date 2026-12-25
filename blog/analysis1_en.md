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
