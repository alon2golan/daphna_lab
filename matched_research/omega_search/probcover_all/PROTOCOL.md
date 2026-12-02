# Plain ProbCover and additive target uncertainty

**Reference.** Published ProbCover with BYOL features normalized by the authors' loader and a radius of 0.65. Start with no labels. Each batch greedily buys 100 images, and all their observed annotations are retained. Acquisition and both classifiers run without AUM, label filtering, relabeling or rechecks. The archived original ProbCover purchases are used only for identity verification.

**Change.** Let C be the targets already within radius of a purchased or just-selected example. For candidate i, ordinary ProbCover counts the uncovered targets in i's radius ball. The proposed score is the sum of 1+u(j) over precisely those targets. Use unit weights for batch 1. For each later batch, take the m already acquired images, sort them by decreasing similarity to target j, and call their observed labels y1,…,ym. Exclude y1's anchor and draw m times with replacement from the rest. The probability u that the nearest replacement has a different class equals

    b(r) = ((m-r)/(m-1))^m - ((m-r-1)/(m-1))^m
    u(j) = sum over r=1,…,m-1 of b(r) × indicator[y(r+1) != y1]

The same bootstrap code and similarity bank as in additive NPC perform this calculation, using **all** previously acquired observations. Similarity ties use acquisition order. Weights are fixed for each batch. Radius coverage and eligible queries update after each selected example using the original ProbCover select_samples code. Candidate score ties follow its existing first-maximum rule. Uniform target weights reproduce native counts.

**Pairing.** All ten settings use the same 45,000 eligible rows in the same order, seed 0, fixed BYOL bank, clean 10,000-image test set, 100-label batches, and all twenty budgets from 100 to 2,000. Conditions include clean, actual CIFAR-100N human fine labels and synthetic symmetric/asymmetric noise at 20/30/40/50%. The official clean vector is checked against the original full bank before indexing the human annotations. The 300-epoch neural classifier and cosine 1NN each use all acquired labels.

**Verification.** GPU Slurm job 32742179 builds the original graph from the authors' pinned construct_graph source and normalizer. For every budget the actual released select_samples implementation is compared with the new weighted implementation under unit weights and with every acquisition in each of the ten archived original ProbCover sequences. CPU array 32742183 is gated on its success. The initial 0–15 tasks stopped at setup due to an incorrect feature-normalizer import. They were rerun in array 32742243 after correcting the import to the original submission20261019.adapters. Original tasks 16–19 ran successfully with that fix. The ordered purchases were unaffected by the import issue. Candidate and baseline histories store the observed annotations, local and original-bank row order, and per-budget membership hashes. The plain reference's all-label 1NN must also reproduce the archived matched readout within 0.021 percentage points. collect.py checks the histories against the ten pinned annotation vectors and rejects unmatched memberships.

The acquisition root is /cs/labs/daphna/tomn/projects/cifar100_probcover_all_20261202. Each runs/CONDITION/METHOD subdirectory contains history.npz and metrics.csv. one_nn.csv holds the integrity-checked aggregate; units are percentage points on the 0–100 accuracy scale.

## Measured cosine 1NN results

All 400 checkpoints completed for the two arms. Differences below are additive minus original ProbCover in accuracy percentage points. Five primary budgets are 400, 800, 1,200, 1,600, and 2,000; the complete series covers all 17 checkpoints from 400 to 2,000.

| Annotation setting | Primary mean | Wins / 5 | Full-series mean | Wins / 17 |
|---|---:|---:|---:|---:|
| Clean | −0.718 | 1 | −0.836 | 2 |
| CIFAR-100N human | −0.274 | 1 | −0.393 | 2 |
| Symmetric 20% | −0.044 | 2 | −0.164 | 5 |
| Symmetric 30% | +0.176 | 2 | +0.101 | 7 |
| Symmetric 40% | +0.670 | 5 | +0.532 | 13 |
| Symmetric 50% | +0.374 | 3 | +0.324 | 11 |
| Asymmetric 20% | +0.178 | 2 | +0.040 | 7 |
| Asymmetric 30% | −0.258 | 2 | −0.272 | 4 |
| Asymmetric 40% | −0.528 | 1 | −0.565 | 3 |
| Asymmetric 50% | −0.252 | 2 | −0.260 | 5 |

Uniform coverage beat the proposed weighting on average: additive averaged −0.068 points with 21 wins across 50 primary comparisons and −0.149 points with 59 wins across 170 full-series comparisons. The largest benefit appeared at 40% symmetric noise. Each condition has one training annotation draw and shares test images across methods and budgets.

## Measured all-label neural classifier results

All 400 native 300-epoch evaluations finished. Each neural fit's ordered training membership and annotation checksum also matches its acquisition and 1NN row. Additive ProbCover gained +0.280 points over plain ProbCover across the five primary budgets in ten settings, with 29/50 wins. Across all 17 budgets from 400 to 2,000 it gained +0.202 points, with 96 wins, 2 ties and 72 losses. On fixed human annotations the neural head gained +1.144 points (4/5), or +1.319 across the full interval (16/17), although 1NN lost on these same histories. At symmetric 40% the neural head gained +0.880 (5/5) and +0.722 across the full interval (16/17). The clean and asymmetric 40% primary means were −0.250 and −0.384. The single-seed evidence supports a benefit in particular settings, with small pooled gains. [Absolute neural accuracies and membership hashes](../all_label/probcover_native.csv)
