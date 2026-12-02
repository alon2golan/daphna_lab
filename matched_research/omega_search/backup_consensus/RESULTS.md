# Full-pool results

On the frozen 45,000-image BYOL pool, the best new weight was the classifier margin times the original additive bootstrap weight. It retains the same acquisition equation, 100-label batches, stored observations, native classifier and clean test set. Mean gains below cover 17 budgets from 400 to 2,000 under ten annotation conditions. A win is a strictly positive paired difference. See summary.csv for all conditions, all candidates and ties. These are nested budgets from one original annotation draw per synthetic condition.

| Reference | Neural mean (pp) | Neural wins / 170 | 1NN mean (pp) | 1NN wins / 170 |
|---|---:|---:|---:|---:|
| MaxHerding | +0.604 | 127 | +0.470 | 119 |
| Original 1+u | +0.225 | 109 | +0.007 | 81 |
| Lab U-Herding, fixed bandwidth | +0.171 | 94 | +0.471 | 133 |
| Base neighbor JS | +0.589 | 132 | +0.549 | 130 |
| Risk-only | +0.360 | 111 | −0.428 | 41 |

The product gained on MaxHerding in mean neural accuracy on 8/10 settings and won a majority of budgets in 7/10. Against the old additive rule the largest gains came on the original asymmetric 40% (+1.30), symmetric 40% (+0.66) and symmetric 30% (+0.57) draws. Human CIFAR-100N gave −0.17 and symmetric 50% gave −0.28. Neural mean gain against lab U-Herding was +0.63 across asymmetric rates and −0.10 across symmetric rates. No new candidate cleared the prespecified +0.5 pp and majority-wins criterion against all three required controls in a prespecified domain.

The two-factor interaction on neural accuracy was −0.208 pp. The conditional contribution of the bootstrap factor was +0.171 on the classifier-weighted base and +0.379 on the uniform base. This describes interactions between full acquisition policies. Every 100-label warm start had identical purchased rows and observations, with at most 0.03 pp variation in native neural refits. The reported comparison window starts at 400.

Requiring two backups to reject the nearest label averaged +0.114 vs MaxHerding and −0.265 vs 1+u on the native MLP. Requiring both to agree on the same alternative averaged −0.004 and −0.382 respectively. The clean 1NN gain of agreement over 1+u shrank from +1.177 on the two 5,000-image pools to +0.224 on the two 40,000-image pools; its large-pool advantage over MaxHerding was +0.054. Results for the smaller-scale bonus-strength mechanism, replacement-probability screen and single-batch conditional margin are displayed separately in Streamlit.

## Independent check of the strongest neural setting

The original asymmetric 40% draw gave +1.73 pp vs MaxHerding, +1.30 vs original 1+u and +1.06 vs lab U-Herding. On fresh draws 20261231 and 20270101 the neural differences against the same controls were respectively −0.43/−0.84 vs MaxHerding, +0.07/−0.47 vs original 1+u, and +0.19/−0.34 vs lab U-Herding. Thus neither fresh draw confirmed the neural improvement. Nearest-neighbor gains over the original 1+u on the two fresh draws were +0.29 and +0.16 points. The fixed human comparison is displayed once. Read the full paired scores in asym40_validation/.
