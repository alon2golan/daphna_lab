# MaxHerding with a local ball weight

The experiment changes one component of full-pool MaxHerding: the target weight, including the first batch. For batch endpoint B and eligible pool size N, set k = min(N−1, ceil(N/B)). Let T_j be the Gaussian similarity of target j to its kth nearest other training image. This assigns each ball approximately one center's share of the pool at the intended budget. Ties can enlarge the ball. The bank, Gaussian kernel, greedy marginal and downstream evaluations are shared with MaxHerding.

1. Begin with no selected images, and C_j = 0 for each target. C_j is the largest similarity between j and any selected center.
2. At the start of each 100-image batch freeze ω_j = 1[C_j < T_j] / max(1−T_j, ε), with ε the matrix dtype's machine precision. If all weights vanish, use unit weights for that batch.
3. Select the unused image i maximizing Σ_j ω_j max(K_ij−C_j, 0). Set C_j ← max(C_j, K_ij), and repeat until the batch is full. Break equal scores by lowest eligible row index.
4. Evaluate at every 100 labels up to 1,400. The order uses only the training features. Use each condition's own observed annotations to train both evaluators.

For a fixed batch, 1−T_j measures the local ball radius in kernel dissimilarity units. Dividing a marginal improvement by this radius expresses it in local units. Targets already represented within their own ball have zero weight until the next refresh. With weights frozen, each selection is the exact marginal of nonnegative weighted facility location; this argument applies within a batch and offers no classification accuracy guarantee.

Local scales estimated from nearest-neighbor distances have prior art in [self-tuning spectral clustering](https://papers.nips.cc/paper/2004/hash/40173ea48d9567f1f393b20c855bb40b-Abstract.html). This trial places a budget-dependent local scale in the target weight of [MaxHerding](https://arxiv.org/abs/2407.12212). Novelty and empirical benefit remain to be established.

## Decision rule fixed before evaluating the new weight

Use the same budget, feature bank, eligible pool, annotation vector, classifier and seed in each comparison. Keep each reference's own acquisition rule. Primary endpoint is native MLP accuracy; report 1NN separately. Compare against the highest accuracy of MaxHerding, classifier-based U-Herding and ProbCover at each budget. Also retain comparisons against each reference and NPC for context. Count strict wins, with ties contributing zero. Never count missing budgets as wins.

Interpret “almost all” as at least 12/14 strict joint wins and a mean joint gain of at least 0.50 accuracy points within a condition. Assess clean separately. For a synthetic-noise claim require at least 7/8 rate–type conditions including both types. Report the official fixed CIFAR-100N condition separately. For cross-dataset advancement, seek the same regime on CIFAR-100 BYOL, CIFAR-100 SimCLR, and ImageNet50 BYOL; report Barlow and MoCo separately. One seed is a screen; confirmation needs independent seeds and published low-budget competitors before a SOTA claim.

## Submitted jobs

The table identifies the first submission for each bank on Phoenix. Use Slurm accounting and the logs in each directory to distinguish successful export from a canceled dependency. Paths are relative to /cs/labs/daphna/tomn/projects.

| Bank | Selection | Fit array | Export | Output directory |
|---|---:|---:|---:|---|
| CIFAR-100 BYOL | 32906166 | 32906167 | 32906168 | covherding_local_ball_20261211/byol |
| CIFAR-100 SimCLR | 32906193 | 32906194 | 32906195 | cifar100_local_ball_20261211/transfer/simclr |
| CIFAR-100 Barlow Twins | 32906196 | 32906197 | 32906198 | cifar100_local_ball_20261211/transfer/barlow |
| CIFAR-100 MoCo | 32906199 | 32906200 | 32906201 | cifar100_local_ball_20261211/transfer/moco |
| ImageNet50 BYOL | 32906183 | 32906190 | 32906191 | imagenet50_local_ball_20261211 |

Each exporter produces accuracy.csv. The transfer runner includes the matched references in this file. For BYOL and ImageNet50, join the candidate file to the frozen baseline rows from adaptive_coverage/split_20261208/exports/{byol,imagenet50}/accuracy.csv. Use score.py for the direct and joint tests. The archived_screen.csv uses the same code and fixed criterion on twenty past candidates, including the two independent uncertainty placements. Its rows are historical results.
