# Acquisition findings

All accuracy changes are percentage points on the clean CIFAR-100 test set. The primary checkpoints are 400, 800, 1,200, 1,600 and 2,000 purchased labels. Every full-pool comparison starts from the same 100 purchases. The standard acquisition pool contains 45,000 images.

## Risk-only MaxHerding

For each target j, sort the m already purchased examples by their similarity to it. Let y₁ be the closest observed class. Temporarily omit that neighbor and draw m of the remaining examples with replacement. Define u_j as the probability that the closest example in this resample has a different observed class. The code sums known rank probabilities exactly. For the next batch use omega_j = u_j in the original MaxHerding greedy equation. MaxHerding uses omega_j = 1. The matched additive control uses omega_j = 1 + u_j. The purchased labels and evaluation classifier are the same kinds in all three arms. Only the acquisition score changes.

### Full-pool CIFAR-100N

| Purchased | MaxHerding 1NN | Additive control 1NN | Risk-only 1NN | vs Max | vs additive |
|---:|---:|---:|---:|---:|---:|
| 400 | 37.02 | 37.36 | 37.34 | +0.32 | −0.02 |
| 800 | 38.37 | 38.98 | 39.99 | +1.62 | +1.01 |
| 1,200 | 39.11 | 39.72 | 40.65 | +1.54 | +0.93 |
| 1,600 | 39.46 | 40.25 | 40.68 | +1.22 | +0.43 |
| 2,000 | 39.67 | 40.26 | 40.79 | +1.12 | +0.53 |

The mean gain is +1.164 versus MaxHerding, +0.576 versus the additive control, +1.374 versus the lab U-Herding and +1.250 versus base JS. Stratified paired bootstrap intervals over test images are [0.74, 1.59] and [0.23, 0.93] for the first two comparisons. Each bootstrap draw treats all five budgets for one test image together. The intervals condition on the selected sets and fixed human annotations. The human setting was one of eight screened domains.

Risk-only purchased more mislabeled images in the human condition (40.51% vs MaxHerding's 36.80%, averaged over budgets). A post-acquisition diagnostic holds each selected set fixed and evaluates the hypothetical clean label of its nearest anchor. Under this diagnostic the risk-only set scores 0.48 points lower. The measured penalty from using each anchor's actual human label shrinks by 1.64 points. Together these account for the observed +1.16. Clean training labels enter only this retrospective explanation. Training and reported accuracy use the original stored annotations.

### Risk-only replication on small pools

Across three 5,000-image subsets, risk-only gained +1.04 versus MaxHerding in symmetric noise, winning 44/45 budget–rate comparisons. Two unseen pools with independent symmetric 20/30/40/50% annotation draws gave +0.71 and 37/40 wins in total. The offset ablation averaged +0.35 on those new draws. Pool size matters because 2,000 labels cover 40% of a 5,000-image pool and 4.4% of the original pool. See `unit_risk/RESULTS.md`.

## Broadcast disagreement

Native three-step broadcast JS bought the same set of images as MaxHerding at 400 and 1,200 labels in all seven archived clean and synthetic conditions. At 400 labels its median target weight was 1.000011–1.000019 across those conditions.

As a standalone score that buys the top 100 each round, broadcast JS averaged **−5.04** versus MaxHerding and **−3.47** versus random acquisition with 1NN evaluation (0/40 wins against either). Worst-of-two broadcast margin averaged +0.48 versus broadcast JS and −0.09 versus ordinary midpoint margin. On 32 single-batch comparisons from identical MaxHerding histories, broadcast JS averaged +0.01 against MLP-margin querying and −0.27 against continuing MaxHerding. Percentile rescaling and splitting the label pool between committee members are separate follow-ups.
