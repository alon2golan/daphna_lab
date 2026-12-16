# Do broad neighborhoods count too much in a two-view weight?

Two earlier proposed methods worked on clean 1NN. [Effective dimension](MASS_SHRINK.md) reached 38/42 by partially normalizing the influence of each graph direction. [Fixed mix](VOTE_OVERLAP.md) reached 37/42 by using both graph and feature overlap. Compare their combination with **both** parents. On CIFAR-100 BYOL the fixed mix lost four comparisons by at most 0.10 point each. This analysis prompted a follow-up using the existing Effective dimension formula without fitting any parameter.

Write a_s = z_s^T z_j and b_s = f_s^T f_j as in [the averaging study](VIEW_AVERAGE.md). For a selected image s use its graph volume e_s = (C/N) sum_i (z_s^T z_i)^2 and h_s = 1 − rho + rho/e_s, where rho is 1/mean(e). This quantity equals the effective graph dimension divided by C. A source that overlaps many targets has e_s > 1, so it casts less than a full vote. Only change the amount a selected image contributes. Keep omega_j = 1/(1+sum_s r_sj).

* Fixed mix uses r=(a²+b²)/2.
* Graph correction uses r=(h_s a²+b²)/2. Apply the normalization only in the representation where volume was measured. This is also a one-change test against Effective dimension (r=h_s a²).
* Both corrections uses r=h_s(a²+b²)/2. Treat the source itself as less informative whenever it is a graph hub.

Same validation ranking, all conditions and banks, 1NN and MLP advancement rule as in VIEW_AVERAGE.md. The five identical 2,000-image parent selection paths were verified in the averaging study. Verify the graph-only Effective dimension paths again. Require a gain over both simpler parents before recommending extra complexity. Current and preceding comparisons repeatedly use common data. Test observations inform which ideas to explore and all findings are provisional.

## Extra check informed by test performance

Graph correction won on the minimum validation gain and had a positive validation advantage over the fixed mix on all three banks. It proceeds to the 300-epoch MLP as planned. Both corrections won 39 of 42 clean 1NN tests. This prompted a second, explicitly exploratory MLP check on that rule, on all the same settings and labels as Graph correction. No new coefficient, selection policy or comparison reference. Evaluate the same active learning orders on the MLP and record the 1NN test reuse when interpreting the results.

## Training pool sensitivity

A 39/42 win count on the original pools includes only a +0.02 point advantage over the fixed mixture. Before seeing the new subset scores, fix one follow-up. Rebuild Both corrections and Fixed mix for the previous five random 80% subsets on each of the three primary banks. Rebuild all distances, graph and feature directions inside each subset. Reproduce Effective dimension (the graph-only parent) exactly before comparing the three. Only the training inputs change. Evaluate 1NN from 100 to 1,400, all archived clean and synthetic conditions, and fixed, aligned CIFAR-100N human labels. Require a positive average advantage over each simpler parent in at least 12 of the 15 clean pools to recommend the new correction. Report the comparison to the existing ball controls separately. No MaxHerding or U-Herding results are available for these subsets. Overlapping training subsets with the same test set quantify sensitivity to the pool, not independent replications.

## Original pools

Choose [coverherding ablation](http://127.0.0.1:18510/coverherding-ablation) → **Support normalization → Original pools → Two views → Scorecard**. Select **Accuracy vs. reference** for paired curves. Set the reference to **Fixed 50/50 mix** to isolate the graph correction or **Best of three** for the primary comparison. On this page the evaluation head never changes which images were selected. All rows include all losses and ties.

| Clean, cosine 1NN, 100–1,400 | Graph correction vs best of three | Both corrections vs best of three | Both vs fixed mix | Both vs Effective dimension | Both, different labels vs fixed at 1,400 |
|---|---:|---:|---:|---:|---:|
| CIFAR-100 BYOL | 11/14 +0.454 | 12/14 +0.567 | +0.022 | +0.046 | 41 |
| CIFAR-100 SimCLR | 14/14 +0.792 | 14/14 +0.794 | −0.049 | +0.154 | 105 |
| ImageNet50 BYOL | 13/14 +1.000 | 13/14 +0.886 | +0.091 | +0.034 | 112 |

The rule chosen on training validation (Graph correction) reached 38/42 (+0.749 points) against the best family per budget. Both corrections reached 39/42 (+0.749). Through 2,000 it reached 56/60 (+0.667), with published U-Herding missing beyond 1,400 except on BYOL. On Barlow Twins and MoCo the 1,400 results are 11/14 (+0.418) and 10/14 (+0.306). These additional banks lack published U-Herding. The original 15 paths are pinned in view_volume_lock.csv. All 10,000 selections by the graph-only control were reproduced.

**How much did changing the multiplier contribute?** Both corrections gained 0.364 points against the same kernel with unit weight (34/42). It gained 0.078 against Effective dimension (25/42) and 0.021 against the fixed mix (19/42). Most of the gain over the paper comparisons is already present in the simpler parent. Neither correction warrants a general claim of improvement over that parent.

### What did we actually compare?

[MaxHerding](https://arxiv.org/abs/2407.12212) uses a generalized coverage objective. [ProbCover](https://arxiv.org/abs/2205.11320) uses balls. [U-Herding](https://arxiv.org/abs/2412.20644) uses classifier uncertainty. The proposed acquisition uses the greedy coverage increment from MaxHerding, replacing two components relative to Gaussian unit-weight MaxHerding. The kernel shares ball credit along the training graph, and the weight discounts already represented targets. The *single change* against the Fixed mix parent is the multiplier h_s. No label, test image or classifier prediction enters that multiplier.

1. Use the N unit training features. For each image find its 13 nearest **other** images. Form the directed adjacency M, the symmetric sum A=M+Mᵀ and its degree matrix D. Normalize the rows of the top C eigenvectors of D^(−1/2) A D^(−1/2) to obtain z. Set f to the centered, renormalized original features.
2. Set B_it to the mean of three indicators that image t is inside a ball around i. Radii are 0.600/0.625/0.650 for CIFAR and 0.825/0.850/0.875 for ImageNet50. Let P be the row-normalized transpose of I+M. The kernel K_ij = sum_t B_it max(0,z_iᵀz_t) P_tj gives each candidate i credit for the targets j reached through t.
3. Start with no selected images. With S selected, set b_j=max_{s in S} K_sj (initially zero). For Both corrections use omega_j=1/(1+sum_{s in S} h_s ((z_sᵀz_j)²+(f_sᵀf_j)²)/2). Precompute h as above with the small matrix ZᵀZ. Choose the unselected i maximizing sum_j omega_j max(K_ij−b_j,0). Update b and omega immediately even within a batch. Use integer rounding at 10^5 on K and omega, resolving ties by smaller pool index. Monotone weights and coverage make prior gains valid upper bounds for the heap search.
4. Score each prefix using every received annotation. Hold feature bank, clean test targets, label corruption and classifier training protocol fixed across the paired arms. Only NPC has its native AUM retention rule. Human-label results use the same aligned CIFAR-100N vector, kept separate from synthetic rates.

| Clean 1NN reference | Both corrections wins | Mean difference (points) |
|---|---:|---:|
| MaxHerding | 42/42 | +3.305 |
| Published U-Herding | 42/42 | +4.496 |
| Full-pool U-Herding | 42/42 | +4.000 |
| Tuned fixed ProbCover | 39/42 | +0.891 |
| Highest of the three families at each budget | 39/42 | +0.749 |
| Include NPC with AUM-retained labels | 37/42, 2 ties | +0.681 |
| Allow seven ProbCover radii at every budget | 38/42 | +0.607 |
| Best of six Fermat variants alone per budget | 33/42 | +0.734 |
| Wider set per budget, including NPC and Fermat | 31/42, 1 tie | +0.390 |

The [Fermat ProbCover](https://arxiv.org/abs/2611.13448) comparison uses our archived graph implementations, powers 2, 3 and 5, with or without self-coverage. Each fixed implementation yielded 38–40 wins for Both corrections. Both corrections won 42/42 over TypiClust and calibrated ProbCover separately. The wider comparison takes the strongest of these extra controls, NPC and the primary families at every budget, giving 7/14 on BYOL (+0.062), 11/14 on SimCLR (+0.345) and 13/14 on ImageNet50 (+0.763). The exact combination of graph and feature weights is an experimental proposal. These ingredients have prior work and originality is unverified.

### Sensitivity to image sampling and method selection

Each bootstrap draw resamples test images within class and preserves a single image's entire 14-budget trajectory across all methods. Best of three is selected afresh per budget in each draw. A second check pairs the two CIFAR feature banks by test-image index and samples ImageNet50 separately. It uses 2,000 joint draws, standardizes each mean gain by its bootstrap standard deviation and takes the 95th percentile of the maximum absolute standardized deviation from the point estimate over all seven two-view rules and three banks. Apply the resulting common factor of 2.748 to each standard deviation. The separate CIFAR-100N comparison uses 14 cells.

| Both corrections vs best of three | Pointwise 95% (pp) | Approximate simultaneous 95% (pp) | Pointwise 95% vs fixed mix (pp) |
|---|---:|---:|---:|
| CIFAR-100 BYOL | +0.221 to +0.848 | +0.130 to +1.005 | −0.061 to +0.105 |
| CIFAR-100 SimCLR | +0.346 to +1.198 | +0.194 to +1.394 | −0.158 to +0.060 |
| ImageNet50 BYOL | +0.189 to +1.451 | −0.006 to +1.778 | −0.117 to +0.306 |

ImageNet50 is borderline with the simultaneous comparison. For Graph correction the simultaneous lower limits are +0.025, +0.197 and +0.104 respectively. The bands quantify test-image sampling only, conditional on the frozen procedures. They omit the earlier searches, training variation, and choices influenced by test scores, including the radius work. This is exploratory evidence for a clean 1NN method.

### Noise, scored separately

Over the three primary banks at 100–1,400, Both corrections beats the strongest of three in 68/168 symmetric comparisons (−0.125 points) and 98/168 asymmetric comparisons (+0.196), using 20%, 30%, 40% and 50%. With NPC included this drops to 34/168 (−6.461) and 58/168 (−1.496). Fixed human CIFAR-100N gives 15/28 (+0.244) or 4/28 (−4.264) with NPC. The graph-only correction wins 67/168 symmetric (−0.097), 100/168 asymmetric (+0.177) and 14/28 human (+0.116) against the strongest three. A noisy-label claim fails.

## Neural and smaller-pool checks

All 140 300-epoch MLP evaluations were matched to the exact 1NN memberships, batches, seed and annotations. Both corrections wins 11/14 (+0.246), 12/14 (+0.710), and 0/14 (−1.189) on CIFAR-100 BYOL, CIFAR-100 SimCLR and ImageNet50 BYOL respectively. Its average against the per-budget maximum of the three families is −0.077 (23/42), vs fixed mix +0.107 (21/42). Graph correction is at −0.090 (21/42) vs strongest and +0.094 (22/42) vs fixed mix. The separate human-label result vs strongest is −0.354 (7/28) and −0.458 (6/28) respectively. The ImageNet50 weakness persists.

The 15 rebuilt pools reproduced all 21,000 previous Effective dimension choices, 2,030 control checkpoints and their membership keys. The table counts how many of the 70 clean subset-budget pairs per bank Both corrections won using 1NN. Every eligible training subset contained 80% of the original pool. Best ball coverage takes the highest of both fixed ProbCover controls and ordinary three-ball coverage at each budget.

| Bank | Best ball coverage | Same kernel, unit weight | Fixed mix | Effective dimension |
|---|---:|---:|---:|---:|
| CIFAR-100 BYOL | 53/70 +0.485 | 65/70 +0.869 | 27/70 −0.045 | 34/70 +0.021 |
| CIFAR-100 SimCLR | 58/70 +0.682 | 53/70 +0.359 | 31/70 +0.005 | 30/70 −0.006 |
| ImageNet50 BYOL | 68/70 +1.210 | 48/70 +0.205 | 43/70 +0.157 | 46/70 +0.138 |

Both corrections has a positive mean against Best ball coverage in all 15 pools (+0.792 overall), also 15/15 against unit weight (+0.478), but only 8/15 against the fixed mix (+0.039) and 9/15 against Effective dimension (+0.051). The additional correction fails the 12/15 screen against its simpler parents. The fixed mix also beats Best ball coverage in 15/15 pools (+0.753). We would keep the simple mix and show the correction as an ablation. Choose **Support normalization → 80% subsets** to inspect individual training pools. The strongest evidence is for the complete family versus the three main reference families under clean 1NN. Other classifiers and the full set of other methods remain limitations.

## Reproduce

Follow [the shared launch instructions](VIEW_AVERAGE.md) first. For the two neural and sensitivity checks use the same local environment.

```sh
set -e
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for bank in byol simclr imagenet50; do
    python view_volume.py fit "$bank" 0 1
    python view_volume.py second "$bank" 0 1
    python view_pools.py "$bank"
done
python view_volume.py mlp
python view_pools.py score
python view_controls.py
python view_intervals.py
python view_family.py
python test_views.py
```
