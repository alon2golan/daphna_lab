# Subtract the background probability from the top two classes

This is an acquisition experiment. The classifier comparison uses existing histories and is reported separately. Freeze the following formulas before scoring any new histories. The direct parent is the lab's full-pool, fixed Gaussian bandwidth h = 1 implementation of [U-Herding](https://proceedings.iclr.cc/paper_files/paper/2025/hash/0302fb83c62991efbccf0a003e4f5a92-Abstract-Conference.html). Include the separate released adaptive U-Herding selector as an external benchmark.

Use the identical first 100 MaxHerding selections in all three arms. Fit the parent's acquisition classifier and temperature on each arm's own labeled images. At an eligible target let the sorted calibrated class probabilities be p₁ ≥ p₂ ≥ … ≥ p_C. Replace only the target weight, fixed for the next batch.

| Arm | Weight |
|---|---|
| Original U-Herding | 1 − (p₁ − p₂) |
| Two-class control | 2 p₂ / (p₁ + p₂) |
| Background-adjusted | 2 (p₂ − r) / (p₁ + p₂ − 2r), where r = mean(p₃,…,p_C) |

Use one if all class probabilities are equal. When C = 2, set r = 0. If the entire pool has zero weight, fall back to a unit vector, logging the event. The two-class control renormalizes the top two probabilities. The proposed rule additionally subtracts the same average of the remaining classes from both. This is a heuristic for separating two plausible classes from a diffuse tail. It can undervalue genuine many-class ambiguity.

**Why this formula.** With probability vector p replaced by q = a p + b for constants a > 0 and b shared by the classes, ranks are unchanged. The background becomes ar + b. Both excess probabilities therefore scale by a and the ratio is invariant. When every class is flipped to a uniformly random different class with probability η, the conditional vector transforms this way with a = 1 − η C/(C−1), b = η/(C−1). See [Priebe et al.](https://arxiv.org/abs/2210.15083). The ordinary margin contracts by a, so the original uncertainty moves toward 1. A trained network need not output the exact corrupted conditional distribution. There is no invariance claim for asymmetric label flips or a proof of improved accuracy.

For (0.6, 0.3, 0.05, 0.05) the original weight is 0.70, the control 0.667 and the proposed weight 0.625. Mix the distribution halfway with uniform to get (0.425, 0.275, 0.15, 0.15). The weights become 0.85, 0.786 and 0.625. A common probability background affects only the first two.

At each choice i maximize the original sum over j of ωⱼ [Kᵢⱼ − Cⱼ]₊. Here Kᵢⱼ = exp(−‖zᵢ−zⱼ‖²), using raw unit features. Cⱼ is the largest similarity to any selected image so far, updated after each selection. Obtain ordinary labels only after all 100 picks, retain all of them and repeat to 1,400. Check the same-history raw margin at the first changed round and record set overlap within every prefix. The original 300-epoch MLP and raw cosine 1NN remain unchanged. No prototype classifier or extra annotations enter this test.

**Scope.** Run the three independent acquisition histories on the original BYOL and SimCLR CIFAR-100 banks and ImageNet50 BYOL. Use clean, symmetric and asymmetric 20/30/40/50 percent plus fixed official human CIFAR-100N separately on both CIFAR banks. The pinned loader validates all 50,000 clean labels and the official fine-label checksum before subsetting. Keep the original clean tests and classifier seed zero. Primary MLP budgets are 100, 400, 800 and 1,400. Score 1NN every 100. The comparison uses calibrated ProbCover, historical 0.65 ProbCover, raw MaxHerding and both the archived and the freshly replayed U parent. Add the exploratory test-selected ProbCover baseline when matched MLP scores exist. Check the wider published controls separately. Advance to full native curves at 3/4 strict wins with +0.50 pp mean versus the strongest primary control and positive mean versus the two-class control on clean or at three rates within a noise family. Final target remains at least 12 strict wins of 14 across the same regime on all banks, followed by replication. One draw cannot establish SOTA.
