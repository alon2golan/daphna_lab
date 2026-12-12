# Reliability-weighted balanced transport

Frozen 2026-12-12 before fitting the candidate. This is a semi-supervised classifier on the exact archived 1,400-image raw MaxHerding order. Every arm receives the same label at the same index. The study asks whether hard examples that estimate their class mean precisely should limit movement towards a disagreeing unlabeled centroid.

## Published parent and pool adaptation

Hu, Gripon and Pateux use square-root features, unit normalization, separate support/query centering and unit normalization again. They initialize each class center at its observed mean, use balanced entropy-regularized transport (inverse temperature 10), and update centers by 0.2 towards the hard-plus-soft class mean for 20 iterations. The original episode assigns both supplied support and a balanced unlabeled query set to the same known classes. [Paper](https://arxiv.org/abs/2006.03806) · [Authors' code, pinned version](https://github.com/yhu01/PT-MAP/blob/4ee7cc6e196c52b62c6c1115d895d5f149aa753e/test_standard.py)

Use only eligible training images for fitting. At each budget split these into labeled support and its unlabeled complement. Fit separate support and unlabeled means for the transforms; transform each held-out test image with the fitted unlabeled mean. Apply the released square root of feature plus 1e-6 if the training feature bank is nonnegative. On a signed bank retain the features without a square root and perform the same normalization and centering. Record raw minima. Omit QR because it is an isometry of the feature vectors and preserves all squared distances. Only observed classes can receive or predict labels in any arm. Each unlabeled training row has unit transport mass and each observed class has the same column mass, regardless of its observed class size. Use the final training column dual when scoring each test point independently. Never center, rebalance or estimate a parameter on the test set.

## Single difference

Let `l_c` be the labeled mean of class c, `n_c` its count, `u_c` the current unlabeled soft centroid and `U_c` its assigned mass. Every step updates the old mean by 0.2 towards `(1-a_c)l_c + a_c u_c`. The four prespecified arms are

| Arm | Fraction given to the unlabeled centroid |
|---|---|
| Adapted PT-MAP | U_c / (U_c + n_c) |
| Equal mass control | 1/2 |
| 1:3 mass control | 3/4, the mass ratio of the published five-shot/fifteen-query example |
| Reliability | min(1, (v/n_c) / squared_distance(l_c,u_c)) |

Use 1 for an exactly zero discrepancy. Pooled v is total squared within-observed-class distance to the observed class means divided by the sum of n_c−1 across observed classes. Singleton classes contribute zero degrees of freedom. Use v=1 when all observed classes are singletons. Under independent unbiased within-class draws v/n_c estimates squared error of the observed mean; this motivates a heuristic, without assuming active samples or noisy labels satisfy this model. Preserve the released transport, damping and epoch count throughout. Store the resulting per-class fractions and column/row errors.

## Test and decision

Compare the original frozen CIFAR-100 SimCLR, CIFAR-100 BYOL (45,000 eligible training examples each) and ImageNet50 BYOL (57,847). Clean gets all budgets from 100 to 1,400 by 100. Fixed synthetic symmetric and asymmetric 20%, 30%, 40% and 50% each get 100, 400, 800 and 1,400. Both CIFAR banks also receive the pinned CIFAR-100N human labels aligned against the full clean bank before indexing. Use original clean test labels. Primary matched four-budget comparison is versus the adapted parent and the stronger of the fixed fractions in each cell. Also show the best of frozen supervised, diffusion and Correct & Smooth heads on the same labels, plus published acquisition/classifier controls available on identical pool, noise and budget. Report missing reference coverage explicitly. Report clean and symmetric first, human separately. A candidate must beat its direct parent and strongest fixed alternative in at least three of four primary budgets, with mean improvement at least 0.5 percentage points in each claimed setting. Additional clean budgets and dataset transfer are verification. Never promote an improvement over a weak mass control into an acquisition or unconditional SOTA claim.

Validate all 20 iterations of the parent against the pinned released reference on a small balanced episode before fitting. Store original membership and annotation hashes, official-test predictions for all four arms, and the reference reproduction receipt. All official scores, including unfavourable ones, will be public within this study.
