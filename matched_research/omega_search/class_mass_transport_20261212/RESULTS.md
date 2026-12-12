# Uniform class-mass U-Herding

The calibrated acquisition classifier stays fixed within each batch. A single ratio adjustment or its converged KL projection changes the top-two probability margin used to weight targets. All scoring uses the unchanged classifier. The direct parent uses the fixed-bandwidth, full-pool implementation. The authors’ released adaptive implementation appears separately in the comparisons. [U-Herding paper](https://openreview.net/pdf/0b53a1002679bae2e0fe9413650fffef50d01b4d.pdf) · [Frozen method, formulas, and controls](PROTOCOL.md)

Scores below are strict wins / completed primary budget comparisons and mean native accuracy change in percentage points. Primary budgets are 100, 400, 800, 1,400. The first 100 labels must tie the raw U parent. The eight-reference column requires all eight actual scores in every included cell.

| Bank | Method | Regime | vs matched raw U | vs released U | vs Netta NPC | vs strongest three | vs strongest eight |
|---|---|---|---:|---:|---:|---:|---:|
| fresh_simclr | projected_margin | clean | 3/4, +0.29 | — | — | 1/4, -0.51 | — |
| fresh_simclr | projected_margin | symmetric | 7/16, +0.01 | — | — | 2/16, -1.52 | — |
| fresh_simclr | projected_margin | asymmetric | 3/16, -0.35 | — | — | 0/16, -2.05 | — |
| fresh_simclr | projected_margin | cifar100n | 2/4, +0.11 | — | — | 1/4, -0.73 | — |
| fresh_simclr | ratio_margin | clean | 1/4, -0.05 | — | — | 0/4, -0.85 | — |
| fresh_simclr | ratio_margin | symmetric | 5/16, -0.11 | — | — | 2/16, -1.64 | — |
| fresh_simclr | ratio_margin | asymmetric | 5/16, -0.20 | — | — | 1/16, -1.89 | — |
| fresh_simclr | ratio_margin | cifar100n | 1/4, +0.17 | — | — | 1/4, -0.68 | — |
| simclr | projected_margin | clean | 1/4, -0.16 | 2/4, -0.21 | 4/4, +1.65 | 0/4, -1.11 | 0/4, -1.22 |
| simclr | projected_margin | symmetric | 4/12, -0.07 (partial) | 8/12, +0.55 (partial) | 3/12, -1.97 (partial) | 0/12, -1.42 (partial) | 0/12, -2.91 (partial) |
| simclr | projected_margin | asymmetric | 1/12, -0.40 (partial) | 7/12, -0.01 (partial) | 8/12, +0.43 (partial) | 0/12, -1.30 (partial) | 0/12, -2.07 (partial) |
| simclr | projected_margin | cifar100n | 1/4, -0.19 | 2/4, -0.17 | 1/4, +0.08 | 1/4, -1.18 | 0/4, -1.75 |
| simclr | ratio_margin | clean | 2/4, +0.16 | 2/4, +0.11 | 4/4, +1.97 | 1/4, -0.79 | 1/4, -0.90 |
| simclr | ratio_margin | symmetric | 5/12, +0.05 (partial) | 9/12, +0.67 (partial) | 3/12, -1.84 (partial) | 1/12, -1.29 (partial) | 0/12, -2.78 (partial) |
| simclr | ratio_margin | asymmetric | 1/12, -0.35 (partial) | 7/12, +0.05 (partial) | 9/12, +0.49 (partial) | 0/12, -1.25 (partial) | 0/12, -2.02 (partial) |
| simclr | ratio_margin | cifar100n | 2/4, +0.18 | 2/4, +0.20 | 3/4, +0.45 | 1/4, -0.81 | 0/4, -1.39 |
| byol | projected_margin | clean | 1/4, -0.12 | 2/4, -0.19 | 2/4, +1.03 | 0/4, -2.69 | 0/4, -2.69 |
| byol | projected_margin | symmetric | 4/16, -0.23 | 11/16, +1.02 | 2/16, -2.40 | 0/16, -2.20 | 0/16, -3.18 |
| byol | projected_margin | asymmetric | 7/16, +0.26 | 6/16, -0.76 | 8/16, -0.26 | 4/16, -1.75 | 2/16, -2.19 |
| byol | projected_margin | cifar100n | 0/4, -0.26 | 4/4, +1.17 | 1/4, +0.38 | 0/4, -1.36 | 0/4, -1.73 |
| byol | ratio_margin | clean | 2/4, +0.16 | 3/4, +0.10 | 3/4, +1.32 | 0/4, -2.40 | 0/4, -2.40 |
| byol | ratio_margin | symmetric | 4/16, -0.18 | 11/16, +1.08 | 3/16, -2.35 | 0/16, -2.14 | 0/16, -3.13 |
| byol | ratio_margin | asymmetric | 6/16, +0.21 | 5/16, -0.81 | 7/16, -0.32 | 3/16, -1.81 | 1/16, -2.24 |
| byol | ratio_margin | cifar100n | 0/4, -0.36 | 3/4, +1.06 | 1/4, +0.27 | 0/4, -1.47 | 0/4, -1.84 |
| imagenet50 | projected_margin | clean | 1/4, -0.18 | 0/4, -0.87 | 4/4, +14.68 | 1/4, -0.18 | 0/4, -0.87 |
| imagenet50 | projected_margin | symmetric | 7/16, +0.00 | 6/16, -0.33 | 16/16, +27.54 | 5/16, -0.17 | 2/16, -0.74 |
| imagenet50 | projected_margin | asymmetric | 6/16, +0.14 | 3/16, -1.18 | 16/16, +35.51 | 5/16, -0.23 | 1/16, -1.54 |
| imagenet50 | ratio_margin | clean | 3/4, +0.38 | 2/4, -0.31 | 4/4, +15.24 | 3/4, +0.38 | 2/4, -0.31 |
| imagenet50 | ratio_margin | symmetric | 8/16, +0.34 | 9/16, +0.01 | 16/16, +27.88 | 7/16, +0.17 | 3/16, -0.40 |
| imagenet50 | ratio_margin | asymmetric | 9/16, +0.31 | 6/16, -1.01 | 16/16, +35.67 | 8/16, -0.06 | 3/16, -1.37 |

Fresh CIFAR uses a separately reconstructed feature bank and an independent synthetic draw. Its parent comes from the separately reproduced CPU run. The matched parent on each sealed bank is the concurrently replayed full-pool U classifier. Published panels retain the archived raw U, MaxHerding, ProbCover, released U-Herding, TypiClust, calibrated ProbCover, Netta’s original NPC with its own classifier and weighted NPC. The paired file also gives archived raw U separately.

| Bank | Native scores | 1NN scores |
|---|---:|---:|
| fresh_simclr | 80 | 280 |
| simclr | 332 | 364 |
| byol | 420 | 420 |
| imagenet50 | 378 | 378 |

For two images with cat/dog probabilities (0.8, 0.2) and (0.3, 0.7), raw U-Herding weights them 0.40 and 0.60. Their average cat probability is 55%. After projection the two diagonal probabilities are each 0.753, assigning each image an uncertainty weight of 0.493. The original kernel then decides which image adds more coverage.

[All checkpoints and individual references](paired.csv) · [Four- and fourteen-budget summaries](summary.csv) · [Same-history changes and class-mass residuals](mechanism.csv)

The unchanged calibrated weight matched its original target vector in all 377 replayed classifier rounds. 27/29 finished reference runs matched every archived position and 27/29 matched the full set of 1,400 labeled images. [Parent replay receipts](parent_replay.csv)

With the archived input set and saved classifier in each round, the additional reproduction on the original NVIDIA GeForce RTX 2080 Ti node matched 1400/1,400 CIFAR SimCLR symmetric-30 positions. The replayed-parent column retains the concurrently computed comparison. [Original-node audit](simclr/audit/sym30.json)

## What changed at the first classifier fit

After 100 clean labels, 75 classes had appeared. On the other 44,900 eligible training images, projected top-class accuracy rose from 28.85% to 29.81%. It changed 9,127 winners, including 3 new predictions for never-labeled classes. Under symmetric noise the acquisition classifier’s change ranged from +8.06 to +11.45 pp. Single-step alignment achieved slightly higher accuracy at each symmetric rate. This post-hoc diagnostic uses clean training labels only after the acquisition trajectories were frozen. [Prediction and class-mass diagnostics](fresh_simclr/cold_mechanism.csv)

## Clean data, all 14 budgets

| Bank | Method | vs matched raw U | vs released U | vs Netta NPC | vs strongest eight |
|---|---|---:|---:|---:|---:|
| simclr | projected_margin | 8/14, +0.11 | 7/14, +0.18 | 14/14, +1.99 | 0/14, -0.92 |
| simclr | ratio_margin | 10/14, +0.21 | 7/14, +0.28 | 14/14, +2.08 | 1/14, -0.83 |
| byol | projected_margin | 3/14, -0.09 | 8/14, -0.22 | 10/14, +1.03 | 0/14, -2.70 |
| byol | ratio_margin | 2/14, -0.04 | 8/14, -0.17 | 11/14, +1.08 | 0/14, -2.65 |
| imagenet50 | projected_margin | 8/14, +0.02 | 2/14, -0.57 | 14/14, +13.30 | 2/14, -0.58 |
| imagenet50 | ratio_margin | 7/14, +0.13 | 3/14, -0.46 | 14/14, +13.41 | 2/14, -0.47 |
