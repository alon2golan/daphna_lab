# Can the two-view weight itself transfer?

Check the mechanism behind [Graph prediction](VIEW_SPLIT.md). Freeze three existing kernels, two existing weights and a unit control. Use the exact first 100 of each unweighted selector in all its arms. Starting with label 101, vary only the weight. No labels enter the selection rule. This separates the contribution of the multiplier from the first 100 and from the choice of kernel. The previously reported 41/42 experiment used the weight from the very start with the shared kernel. Compare it separately to isolate the starting batch.

* ProbCover uses one binary ball with the previous fixed radii, 0.600 on CIFAR-100 BYOL, 0.650 on SimCLR and 0.825 on ImageNet50 BYOL.
* MaxHerding uses the original full-pool Gaussian at bandwidth one with exact residuals after the first 100.
* Shared votes uses the previous 13-neighbor agreement and the mean of three binary balls.

For each fixed kernel K select the available image maximizing the sum over targets j of the positive part of K_ij minus its best previous value, multiplied by omega_j. Recompute the graph and visual support after each selection, including unlabeled selections in the current batch. Unit control uses 1. Fixed mix uses 1/(1+sum of squared graph and centered feature cosines averaged across the two views). Graph prediction changes only the second cosine to use the unit rows of Q(QᵀF), with Q a thin orthonormal basis for the graph coordinates and F the original centered unit feature matrix.

Freeze all orders, verify all 18,000 parent choices. Report original cosine 1NN at 100–1,400 in steps of 100 and secondarily to 2,000. Test on clean, symmetric and asymmetric noise 20–50%, and the fixed human annotations on both CIFAR banks. Verify all clean entries before subset indexing. Use original clean test labels. The primary question is whether the same weight improves its parent on all three clean banks for both original kernels. Also report the best of three, including both U-Herding versions, and a separate comparison adding NPC. A credible transfer must win at least 12/14 and gain at least half a point on every bank. Prior tests and radius choices make this exploratory.

## Results from 16 December

The [weight-only page](http://127.0.0.1:18510/coverherding-ablation?study=weight-transfer) uses the same first 100 images on each kernel. All 18,000 parent decisions, all 1,740 parent checkpoint scores, memberships and annotation hashes matched. The first replay had converted the graph to double precision before constructing the shared kernel. That exchanged two ImageNet50 choices at positions 1,677–1,678. Rebuild using the original precision for every bank. The [final manifest](split_transfer_lock.csv) was sealed before scoring. It has SHA-256 4a2aecc24ae6b22c99eebf623beef2d8cbc170a49777a384a2ab11d21c6b235c.

Graph prediction with cosine 1NN, 100–1,400 labels. Each entry gives strict wins and average percentage points. The common first 100 tie the unit parent. “Best” uses the strongest of MaxHerding, both available U-Herding versions and the previously fixed ProbCover at each budget.

| Kernel | Clean vs. own parent | Clean vs. best | Symmetric 20–50% vs. best | Asymmetric 20–50% vs. best | CIFAR-100N vs. best |
|---|---:|---:|---:|---:|---:|
| MaxHerding | 30/42 +0.278 | 1/42 −2.278 | 10/168 −2.646 | 14/168 −2.410 | 10/28 −2.033 |
| ProbCover | 17/42 −0.155 | 15/42 −0.296 | 28/168 −1.434 | 12/168 −1.013 | 11/28 −0.074 |
| Shared votes | 28/42 +0.302 | 38/42 +0.687 | 72/168 −0.177 | 86/168 −0.056 | 20/28 +0.324 |

The weight failed the transfer criterion. On clean data, with the same first 100, the gain against unweighted MaxHerding was +0.229 on BYOL, +0.601 on SimCLR and +0.006 on ImageNet50. Against plain ProbCover it was +0.168, −0.041 and −0.591. Shared votes with the weight beat the three references at 13/14, 12/14 and 13/14, and won 37/42 overall (+0.620) if also including NPC.

### What explains the earlier 41/42?

These [successive changes](split_transfer_parts.csv) reconstruct the full gain on clean data. The starting batch changes later selections too. The decomposition depends on the order of the changes.

| Bank | ProbCover vs. best | Switch to shared votes | Turn on weight from 101 | Also weight first 100 | Total vs. best |
|---|---:|---:|---:|---:|---:|
| CIFAR-100 BYOL | −0.296 | +0.161 | +0.643 | +0.071 | +0.578 |
| CIFAR-100 SimCLR | −0.029 | +0.422 | +0.127 | +0.182 | +0.703 |
| ImageNet50 BYOL | −0.100 | +0.997 | +0.137 | −0.043 | +0.991 |
| Mean | −0.142 | +0.527 | +0.302 | +0.070 | +0.757 |

The shared kernel contributes most on ImageNet50 and SimCLR. On CIFAR-100 BYOL the weight contributes more. Treat the full combination as a clean 1NN lead. Its extra feature projection gains just 0.030 points over the simpler mix when both start from zero. The full run's MLP score averages 0.190 below the best of three. The fixed-start comparison only evaluated cosine 1NN. The budgets are nested and the synthetic draws here are single draws.

Use the same pinned inputs, full-pool cache and single-thread environment as [the earlier benchmark](VIEW_AVERAGE.md).

    for bank in byol simclr imagenet50; do python split_transfer.py "$bank"; done
    python split_transfer.py lock
    python split_transfer_score.py
    python ../../../vast_herding_dashboard_20261120/test_split_transfer_panel.py
