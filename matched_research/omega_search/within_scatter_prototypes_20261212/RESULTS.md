# Supervised covariance for the 13-neighbor prototype classifier

On identical MaxHerding labels, the classifier combines the eligible-neighbor covariance with label-conditioned within-class scatter. The prior contributes one observation per feature dimension, and the observed labels contribute one per within-class degree of freedom. Cosine prototypes and the inverse fourth root stay fixed. [Frozen formulas and references](PROTOCOL.md)

| Dataset/features | Draw | Regime | vs original local head | vs shuffled scatter | vs supervised global | vs Ledoit–Wolf LDA | vs strongest earlier panel |
|---|---:|---|---:|---:|---:|---:|---:|
| fresh_simclr | 0 | cifar100n | 3/4, +0.35 | 4/4, +0.13 | 4/4, +0.46 | 4/4, +4.19 | 0/4, -0.68 |
| fresh_simclr | 0 | clean | 4/4, +0.94 | 4/4, +0.16 | 1/4, -0.06 | 4/4, +2.87 | 1/4, -0.18 |
| fresh_simclr | 2026121201 | symmetric | 9/16, +0.25 | 7/16, -0.05 | 14/16, +0.39 | 16/16, +5.70 | — |
| fresh_simclr | 2026121202 | symmetric | 14/16, +0.39 | 9/16, +0.02 | 15/16, +0.42 | 16/16, +6.01 | — |
| fresh_simclr | 2026121203 | asymmetric | 16/16, +0.61 | 12/16, +0.20 | 12/16, +0.24 | 15/16, +3.02 | 1/16, -0.86 |
| fresh_simclr | 2026121203 | symmetric | 12/16, +0.34 | 7/16, -0.04 | 12/16, +0.32 | 16/16, +5.46 | 0/16, -1.24 |

Wins / available primary budget cells and mean gain in percentage points. Primary budgets are 100, 400, 800 and 1,400. The strongest panel is formed per cell using matching published acquisitions, available earlier diffusion/C&S/prototype readouts, and same-label analytic classifiers. Replication draws use the exact archived full annotation-vector hashes. Sealed and reconstructed SimCLR share eligible images.

172 supervised condition–budget cells, each with eight independently recounted prediction vectors. [All method accuracies](accuracy.csv) · [Strict pairings](paired.csv) · [Paired fixed-history, test-image 95% intervals](intervals.csv)
