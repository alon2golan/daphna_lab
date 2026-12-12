# Paired graph-variance acquisition results

The scorecard uses the original 300-epoch MLP and a separate raw cosine 1NN. Core comparisons take the highest score of raw MaxHerding, full-pool U-Herding and fixed ProbCover separately at each budget. A complete expanded comparison additionally requires the released U-Herding, calibrated ProbCover, TypiClust and the direct design arm. The original NPC and Weighted NPC filtered classifiers are individual end-to-end comparisons. CIFAR BYOL also has individual matched comparisons against the earlier additive herding, additive ProbCover, base JS and risk-only acquisitions.

Verified candidate scores currently present: 348 native MLP and 1218 raw 1NN. The archive covers both CIFAR-100 feature banks and ImageNet50. CIFAR-100N has its own row per bank, paired on the official fixed labels.

## How often did the weight help?

Counts below give conditions meeting the stated win and mean-gain thresholds out of all conditions with a complete comparison. Means give equal weight to each checkpoint and each completed condition.

| Candidate | Original parent, native | Core, native | Six paper policies, native | Core, 1NN |
|---|---:|---:|---:|---:|
| spectral_max | 6/29 (-1.09 pp) | 0/29 (-2.58 pp) | 0/29 (-2.99 pp) | 0/29 (-2.40 pp) |
| spectral_pc | 9/29 (-0.25 pp) | 3/29 (-2.95 pp) | 3/29 (-3.36 pp) | 0/29 (-2.08 pp) |
| spectral_direct | — | 0/29 (-6.36 pp) | 0/29 (-6.77 pp) | 0/29 (-5.51 pp) |

### Previous additive weights on CIFAR-100 BYOL

| Candidate versus its earlier additive version | Native settings passing threshold | Mean native gain | Native strict wins |
|---|---:|---:|---:|
| spectral_max | 1/10 | +0.05 pp | 20/40 |
| spectral_pc | 2/10 | -0.72 pp | 13/40 |

## Four native checkpoints by condition

Each entry is mean accuracy gain in percentage points against the strongest core reference at that budget, followed by strict wins out of four. Blank scopes are awaiting a complete four-budget pair.

| Bank | Candidate | Clean | Symmetric 20 / 30 / 40 / 50% | Asymmetric 20 / 30 / 40 / 50% | CIFAR-100N |
|---|---|---:|---|---|---:|
| byol | spectral_direct | -6.20 (1/4) | -5.62 (1/4) / -4.29 (1/4) / -3.81 (1/4) / -3.13 (0/4) | -5.70 (0/4) / -4.75 (0/4) / -4.53 (0/4) / -5.11 (0/4) | -4.39 (1/4) |
| byol | spectral_max | -2.78 (0/4) | -2.56 (0/4) / -2.50 (0/4) / -1.66 (0/4) / -1.56 (0/4) | -1.91 (0/4) / -2.08 (0/4) / -1.93 (0/4) / -2.31 (0/4) | +0.32 (3/4) |
| byol | spectral_pc | -0.83 (0/4) | -0.58 (1/4) / +0.45 (3/4) / +0.10 (2/4) / +0.51 (3/4) | -1.05 (1/4) / -1.57 (0/4) / -0.47 (2/4) / -1.42 (1/4) | -0.71 (0/4) |
| imagenet50 | spectral_direct | -16.76 (0/4) | -17.23 (0/4) / -14.62 (0/4) / -13.08 (0/4) / -10.62 (0/4) | -17.53 (0/4) / -14.65 (0/4) / -10.64 (0/4) / -7.70 (0/4) | — |
| imagenet50 | spectral_max | -5.30 (0/4) | -5.94 (0/4) / -6.21 (0/4) / -5.69 (0/4) / -4.40 (1/4) | -6.17 (0/4) / -7.52 (0/4) / -4.64 (0/4) / -1.63 (0/4) | — |
| imagenet50 | spectral_pc | -12.24 (0/4) | -11.55 (0/4) / -8.89 (0/4) / -7.07 (0/4) / -5.07 (0/4) | -11.38 (0/4) / -9.80 (0/4) / -7.83 (0/4) / -6.93 (0/4) | — |
| simclr | spectral_direct | -2.26 (1/4) | -0.51 (2/4) / -1.25 (1/4) / +0.13 (2/4) / -1.36 (1/4) | -2.34 (1/4) / -2.51 (1/4) / -1.90 (1/4) / -1.48 (1/4) | -0.57 (2/4) |
| simclr | spectral_max | -0.67 (1/4) | -0.65 (1/4) / -0.99 (0/4) / -0.22 (3/4) / -1.18 (0/4) | -1.16 (1/4) / -1.27 (1/4) / -0.78 (1/4) / -0.45 (3/4) | -0.88 (1/4) |
| simclr | spectral_pc | -0.55 (1/4) | +0.35 (3/4) / +0.78 (4/4) / +0.64 (4/4) / +0.42 (3/4) | -0.46 (1/4) / -0.53 (2/4) / +0.45 (4/4) / +0.37 (3/4) | -0.54 (1/4) |

## Predefined expansions

No completed native scope has triggered an expansion.

Pointwise controls and every method's individual curve are available in paired.csv. The stronger published-panel result requires every paper control. The direct design comparison additionally requires the independently evaluated spectral-only order.

## Core reference coverage

| Bank | Conditions | Native reference cells | Raw 1NN reference cells |
|---|---:|---:|---:|
| byol | 10 | 420 | 420 |
| imagenet50 | 9 | 378 | 378 |
| simclr | 10 | 420 | 420 |

The pointwise pairs require matching bank, budget, training seed and full annotation hash. The full coverage CSV enumerates all measured and missing checkpoints by arm, reference and metric. Native and 1NN rows use separate gates. The primary four-budget gate is three strict wins and at least +0.50 percentage points. Budgets 100 to 1,400 use a separate fourteen-point summary. No missing checkpoint contributes a loss or a win.
