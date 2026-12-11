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

## One-step density votes

Let B(t) be the archived ProbCover ball of radius 0.65 around each eligible image t, including t. Let d_j = |B(j)|. Each t moves one unit of mass to the densest member of B(t); it stays in place if no member has strictly higher degree. Break remaining ties by highest Gaussian similarity to t, then lowest row index. Set ω_j to the number of units received and apply unmodified weighted MaxHerding from an empty set. The weights sum to N, including in a bank with many isolated points. The objective equals ordinary MaxHerding evaluated on target rows replicated according to these counts. Candidate centers remain the entire original pool.

This test follows a retrospective observation at 100 clean labels: on ImageNet50 the original radius graph contained 66% singleton balls, and ProbCover selected 37 classes while MaxHerding selected all 50. On CIFAR-100 SimCLR these figures were 45%, 60 classes and 75 classes. On SimCLR ProbCover nevertheless outperformed MaxHerding at 100 labels. These descriptive statistics motivate redistributing mass locally while retaining every singleton. The proposed acquisition uses no class counts, labels or accuracy measurements. Its full details are in density_vote.py; cold_start.py reads only saved orders to calculate the diagnostic.

## Curvature of center bootstrap uncertainty

Start from the archived radius_outer_bootstrap acquisition. At a batch boundary H_j counts the currently uncovered images in the original radius ball around j. Baseline ω_j = H_j(1+u_j), where u_j is the unchanged nearest-label bootstrap instability estimate in [0,1]. The two candidates replace the parenthesized factor with 2^u or 1+log2(1+u), respectively. Both are increasing and have equal endpoints of 1 and 2. The exponential increases the slope near one, and the log increases the slope near zero. At u = 1/2 the multipliers are 1.4142, 1.5 and 1.5850 for exp, linear and log. All three use the released ProbCover first batch, weighted greedy selection over radius edges, and the same all-labeled-data evaluation.

Require the linear control replay to reproduce the first 200 ordered clean acquisitions on each bank. In addition to the three-reference screen above, compare each curve with the linear method on budgets 200–1,400 (the first batch is identical). Report clean, each noise rate and the human condition separately. Relative gains alone do not establish a win over the external references.

The independent cosine 1NN readout uses the saved selections for all 49 bank–annotation combinations. It compares the nonlinear curves and the linear control using the same CPU dot products and the first selected center in a tie. The recomputed linear accuracy agrees with the archived native 1NN at 683 of 686 checkpoints. The remaining three are on Barlow Twins and differ by one test image each. Each direct curve comparison uses the recomputed linear control. In Streamlit, choose ProbCover, Scorecard and 1NN.

Across 637 paired checkpoints after the shared first 100, exponential weighting wins 302 and changes mean cosine 1NN accuracy by −0.004 percentage points against linear. Logarithmic weighting wins 273 and changes accuracy by −0.052 points. Exponential weighting gains 0.26 points on clean SimCLR (12 of 13 wins) and loses 0.11 points on clean ImageNet50 (3 wins, 2 ties and 8 losses). These descriptive results cover one seed; adjacent budgets share labeled images.

The distribution after the common first 100 labels helps interpret the small changes. Averaging the 49 bank–annotation conditions equally, 80.8% of still-uncovered targets have bootstrap uncertainty of at least 0.9. At this batch, the mean absolute target-weight changes are 0.95% for the exponential and 0.98% for the logarithmic rule, relative to linear. Both transformations approach the same multiplier of 2 at the upper endpoint. The per-condition figures are in curve_distribution.csv. The primary native MLP is evaluated separately.

### Completed native MLP results on CIFAR-100 SimCLR

Each entry shows strict wins over the strongest of MaxHerding, classifier U-Herding and fixed-radius ProbCover at 14 budgets, followed by the mean accuracy gain in percentage points. The final column takes the **lowest accuracy of the three variants at each budget** before comparing. Every method used the same observed labels for any shared training image. At 100 labels the curvature variants use the identical ProbCover batch.

| Condition | Linear | Exponential | Logarithmic | All three simultaneously |
|---|---:|---:|---:|---:|
| Clean | 11/14, +0.50 | 13/14, +0.64 | 11/14, +0.32 | 11/14, +0.29 |
| Symmetric 20% | 12/14, +0.72 | 12/14, +0.71 | 12/14, +0.68 | 11/14, +0.58 |
| Symmetric 30% | 8/14, +0.25 | 10/14, +0.35 | 6/14, +0.06 | 6/14, +0.02 |
| Symmetric 40% | 9/14, +0.38 | 9/14, +0.48 | 10/14, +0.23 | 8/14, +0.11 |
| Symmetric 50% | 6/14, +0.04 | 11/14, +0.36 | 7/14, −0.04 | 6/14, −0.11 |

At 20% symmetric noise, all three won together at every budget from 200 through 1,200 labels. At 100 they tied ProbCover. The weakest member trailed the best reference by 0.01 points at 1,300 and 0.30 at 1,400. The family missed its prespecified 12/14 joint-win threshold. When calibrated ProbCover is also included at the four pilot budgets (100, 400, 800, 1,400), the joint result is 2/4 and +0.45 points. Each comparison uses the references available at its specified budgets.

The retrospective test-image analysis uses 2,048 class-stratified bootstrap samples of the original 10,000 clean test images. For each sample reuse the same multiplicity of each image across all methods and budgets, recompute the best reference and weakest family member at each budget, then average over budgets. The central 95% of these averages at symmetric 20% spans +0.15 to +0.80 points. The same family range crosses zero at 30%, 40% and 50%. These are descriptive ranges on fixed trained models and one corruption draw, without adjustment for selecting a promising bank after earlier comparisons. Run `simclr_intervals.py` on the cluster to reproduce the aggregate `simclr_intervals.csv`. The script verifies each classifier's prediction IDs, membership key and measured test accuracy and reports only aggregates. Fresh acquisition and noise-draw results have a separate [40k subpool protocol](../simclr_curvature_confirmation_20261211/PROTOCOL.md).

The secondary cosine 1NN evaluator gives a different picture at 50% symmetric noise on SimCLR. Linear and exponential each beat all three references at 13/14 budgets, by +0.52 and +0.65 points on average. Logarithmic weighting also won 13/14 with a +0.52-point mean. All three won simultaneously at 13/14 with a +0.46-point mean. The native MLP family result at that same rate was 6/14 and −0.11 points.
