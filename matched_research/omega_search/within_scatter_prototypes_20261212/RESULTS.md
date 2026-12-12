# Supervised covariance for the 13-neighbor prototype classifier

On identical MaxHerding labels, the classifier combines the eligible-neighbor covariance with label-conditioned within-class scatter. The prior contributes one observation per feature dimension, and the observed labels contribute one per within-class degree of freedom. Cosine prototypes and the inverse fourth root stay fixed. [Step-by-step method and two-coordinate example](METHOD.md) · [Frozen design and references](PROTOCOL.md)

| Dataset/features | Draw | Regime | vs original local head | vs shuffled scatter | vs supervised global | vs Ledoit–Wolf LDA | vs strongest earlier panel |
|---|---:|---|---:|---:|---:|---:|---:|
| byol | 0 | asymmetric | 7/16, -0.04 | 13/16, +0.27 | 16/16, +0.95 | 16/16, +4.41 | 2/16, -1.27 |
| byol | 0 | cifar100n | 0/4, -0.44 | 3/4, +0.05 | 4/4, +1.11 | 4/4, +6.98 | 0/4, -1.35 |
| byol | 0 | clean | 3/4, +0.58 | 4/4, +0.56 | 4/4, +0.97 | 4/4, +7.00 | 3/4, -0.14 |
| byol | 0 | symmetric | 4/16, -0.66 | 8/16, -0.04 | 15/16, +1.24 | 16/16, +7.29 | 2/16, -2.08 |
| byol | 2026121201 | symmetric | 1/16, -0.79 | 8/16, -0.04 | 16/16, +1.16 | 16/16, +7.01 | 1/12, -1.03 |
| byol | 2026121202 | symmetric | 4/16, -0.98 | 7/16, -0.05 | 16/16, +1.22 | 16/16, +7.07 | 1/12, -1.37 |
| fresh_simclr | 0 | cifar100n | 3/4, +0.35 | 4/4, +0.13 | 4/4, +0.46 | 4/4, +4.19 | 0/4, -0.68 |
| fresh_simclr | 0 | clean | 4/4, +0.94 | 4/4, +0.16 | 1/4, -0.06 | 4/4, +2.87 | 1/4, -0.18 |
| fresh_simclr | 2026121201 | symmetric | 9/16, +0.25 | 7/16, -0.05 | 14/16, +0.39 | 16/16, +5.70 | — |
| fresh_simclr | 2026121202 | symmetric | 14/16, +0.39 | 9/16, +0.02 | 15/16, +0.42 | 16/16, +6.01 | — |
| fresh_simclr | 2026121203 | asymmetric | 16/16, +0.61 | 12/16, +0.20 | 12/16, +0.24 | 15/16, +3.02 | 1/16, -0.86 |
| fresh_simclr | 2026121203 | symmetric | 12/16, +0.34 | 7/16, -0.04 | 12/16, +0.32 | 16/16, +5.46 | 0/16, -1.24 |
| imagenet50 | 0 | asymmetric | 3/16, -0.33 | 8/16, +0.07 | 16/16, +2.90 | 16/16, +9.02 | 1/16, -2.29 |
| imagenet50 | 0 | clean | 4/4, +0.90 | 4/4, +0.79 | 4/4, +2.79 | 4/4, +6.13 | 2/4, -0.35 |
| imagenet50 | 0 | symmetric | 6/16, -0.35 | 8/16, +0.05 | 16/16, +3.86 | 16/16, +18.91 | 4/16, -1.50 |
| imagenet50 | 2026121201 | symmetric | 3/16, -0.65 | 7/16, -0.12 | 16/16, +3.32 | 16/16, +17.29 | 3/12, -0.58 |
| imagenet50 | 2026121202 | symmetric | 1/16, -0.74 | 6/16, -0.15 | 16/16, +3.90 | 16/16, +18.83 | 1/12, -0.82 |
| recovered_byol | 0 | cifar100n | 0/4, -0.44 | 3/4, +0.05 | 4/4, +1.11 | 4/4, +6.98 | 0/1, -2.19 |
| recovered_byol | 0 | clean | 3/4, +0.58 | 4/4, +0.56 | 4/4, +0.97 | 4/4, +7.00 | 3/4, +0.05 |
| simclr | 0 | asymmetric | 16/16, +0.51 | 12/16, +0.14 | 10/16, +0.14 | 15/16, +2.16 | 1/16, -1.36 |
| simclr | 0 | cifar100n | 3/4, +0.35 | 4/4, +0.13 | 4/4, +0.46 | 4/4, +4.19 | 0/4, -0.80 |
| simclr | 0 | clean | 4/4, +0.94 | 4/4, +0.16 | 1/4, -0.06 | 4/4, +2.87 | 1/4, -0.18 |
| simclr | 0 | symmetric | 12/16, +0.14 | 10/16, +0.03 | 15/16, +0.45 | 16/16, +5.68 | 0/16, -1.22 |
| simclr | 2026121201 | symmetric | 9/16, +0.25 | 7/16, -0.05 | 14/16, +0.39 | 16/16, +5.70 | 1/12, -0.33 |
| simclr | 2026121202 | symmetric | 14/16, +0.39 | 9/16, +0.02 | 15/16, +0.42 | 16/16, +6.01 | 6/12, +0.02 |
| stl10_local | -1 | clean | 4/4, +1.52 | 4/4, +0.50 | 1/4, +0.12 | 2/4, +0.18 | 1/4, -0.95 |
| stl10_local | 21 | symmetric | 9/16, -0.05 | 6/16, -0.14 | 13/16, +1.96 | 16/16, +15.42 | 7/16, -0.48 |
| stl10_local | 22 | symmetric | 11/16, +0.22 | 10/16, +0.01 | 13/16, +1.63 | 16/16, +13.54 | 8/16, -0.40 |

Wins / available primary budget cells and mean gain in percentage points. Primary budgets are 100, 400, 800 and 1,400. The strongest panel is formed per cell using matching published acquisitions, available earlier diffusion/C&S/prototype readouts, and same-label analytic classifiers. Replication draws use the exact archived full annotation-vector hashes. Sealed and reconstructed SimCLR share eligible images.

## Clean cross-dataset comparison at all 14 budgets

The published panel requires all eight archived pipeline scores on the sealed banks. Original Correct & Smooth and prior-blend readouts cover the four primary sealed budgets. The comparison at intervening budgets uses the strongest available independently scored readouts. On the additional reconstructions native paper references are available only at the four primary budgets.

| Bank | vs original local | vs shuffled labels | vs supervised global | vs published panel | vs combined panel |
|---|---:|---:|---:|---:|---:|
| fresh_simclr | 14/14, +1.05 | 13/14, +0.22 | 3/14, -0.12 | — | — |
| simclr | 14/14, +1.05 | 13/14, +0.22 | 3/14, -0.12 | 14/14, +3.52 | 9/14, -0.05 |
| byol | 12/14, +0.65 | 13/14, +0.53 | 14/14, +0.69 | 14/14, +3.76 | 12/14, +0.40 |
| imagenet50 | 14/14, +1.10 | 14/14, +0.89 | 14/14, +1.81 | 10/14, +1.40 | 9/14, +0.20 |
| stl10_local | 14/14, +1.73 | 14/14, +0.54 | 2/14, -0.10 | — | — |
| recovered_byol | 12/14, +0.65 | 13/14, +0.53 | 14/14, +0.69 | — | — |

## Clean CIFAR-100 SimCLR at every budget

| Comparison | Wins | Mean gain | Paired test-image 95% interval |
|---|---:|---:|---:|
| local | 14/14 | +1.05 | [+0.87, +1.22] |
| global | 14/14 | +0.25 | [+0.08, +0.42] |
| within_global | 3/14 | -0.12 | [-0.26, +0.02] |
| shuffled_local | 13/14 | +0.22 | [+0.09, +0.36] |
| simple | 14/14 | +5.53 | [+5.11, +5.94] |
| lda_ledoit_wolf | 14/14 | +2.82 | [+2.44, +3.21] |
| ridge_rda | 14/14 | +2.08 | [+1.73, +2.42] |
| previous_readouts | 8/14 | -0.16 | — |

828 supervised condition–budget cells, each with eight independently recounted prediction vectors. [All method accuracies](accuracy.csv) · [Strict pairings](paired.csv) · [Paired fixed-history, test-image 95% intervals](intervals.csv)
