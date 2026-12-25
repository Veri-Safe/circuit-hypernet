# Feature selection and ablation.

For each held-out family, we use development data to select equally sized groups of task-specific SAE features in both models. We remove the selected features’ decoded contributions at all 272 slots, retain the SAE reconstruction residual, and regenerate LoRA. We pair each ablation with an unmodified run using the same batch size.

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
