# December 16 · Angular overlap and revisiting neighborhoods

The live [coverherding ablation](http://127.0.0.1:18510/coverherding-ablation) page has both studies. Pick **Accuracy vs. reference → Angular overlap → Best of three at each budget**. Compare with **Immediate discount** to see what the weight alone added. For the noisy pilots use **Revisiting neighborhoods → Symmetric 50%** and choose Center selection, Vote decay or Region cap. Switch to **Scorecard** for the paired comparisons. The [pseudocode](../../../vast_herding_dashboard_20261120/COVERHERDING_ABLATION.md) also appears under Pseudocode in that tab.

## Clean labels

The strongest win count came from a control. [Positive square](ANGULAR.md) uses the same three-ball shared kernel and immediate update as [Immediate discount](IMMEDIATE_RESULTS.md). Each selected image s contributes max(0,z_sᵀz_j)² to the support of target j, where z is the normalized spectral embedding. Its vote is one divided by one plus support. The only change removes contributions from negative similarities. All tested methods keep the classifier and all their selected labels. The shared kernel itself differs from the original paper methods.

Strict wins / budgets and average change in accuracy points from 100 to 1,400 labels follow. Each row uses one fixed order per method. The reference at each budget is the highest measured MaxHerding, U-Herding or ProbCover score, including the alternative fixed radii and released U when available. The MLP is the same 300-epoch CPU fit. Its U-Herding control is the full-pool classifier version. It also includes the extra BYOL radius of 0.65.

| Dataset and encoder | Positive square 1NN vs. three | vs. immediate parent | vs. three plus NPC | Positive square MLP vs. three |
|---|---:|---:|---:|---:|
| CIFAR-100 BYOL | 13/14 +0.58 | 7/14 +0.01 | 13/14 +0.40 | 9/14 +0.06 |
| CIFAR-100 SimCLR | 13/14 +0.63 | 3/14 −0.03 | 13/14 +0.61 | 12/14 +0.63 |
| ImageNet50 BYOL | 13/14 +0.62 | 6/14 +0.06 | 13/14 +0.62 | 0/14 −1.03 |
| CIFAR-100 Barlow Twins | 10/14 +0.35 | 11/14 +0.09 | See [data](angular_extra_summary.csv) | — |
| CIFAR-100 MoCo | 11/14 +0.34 | 11/14 +0.10 | See [data](angular_extra_summary.csv) | — |

On the first three banks, the selector won 39/42 (+0.61) and 39/42 (+0.54) with the AUM-retained 1NN set included. It won 32/42 (+0.25) against extended controls. Its incremental change over Immediate discount was 16/42 (+0.01). A claim that clipping alone explains the gains is unsupported. Against the original families, Positive square won 21/42 (−0.11) with MLP. The validation-selected Angular buckets achieved 37/42 (+0.53) at 1NN, with only 1/14 (−0.80) at MLP on ImageNet50. See [all four weights](angular_summary.csv), [additional encoders](angular_extra_summary.csv) and [neural fits](angular_mlp_summary.csv).

The [paired intervals](angular_intervals.csv) compare with the strongest full-pool reference, excluding released U. On clean data, Positive square's 95% intervals in points were [+0.26,+0.90], [+0.24,+1.09] and [−0.07,+1.29]. All three intervals vs. its direct parent cross zero. Each bootstrap resamples test images within class 5,000 times and keeps the entire 14-budget trajectory together. It conditions on the original reference choices and selected training sets. Revisiting the same test sets and choosing a candidate after seeing results can inflate gains. These intervals do not account for that selection.

## Noisy labels

The [PC studies](revisit_comparisons.csv) use a shared first 100, then allow any target within radius to vote for a new center strictly closer than its previous labeled image. A target votes only once per batch. The [disagreement reference](NOISE_TRANSFER.md) counts how many of 13 neighbors have a provisional prototype class different from the nearest observed label. We tested [discounting additional votes](REVISIT.md), [limiting total credit per region](VISIT_LIMIT.md) and [spacing candidate centers](CENTER_GUARD.md). The published reference envelope is recomputed independently at each budget. The MLP pilots have three budgets per rate and bank, 400, 800 and 1,400. Each synthetic setting uses one paired draw. All rates in the table are symmetric.

| Rule | Noise rates | 1NN vs. three | MLP vs. three |
|---|---|---:|---:|
| Closer disagreement | 20–50% every 10 points | 140/168 +3.32 | 0/18 −3.98 at 20% and 50% |
| Halve after each label | 20–50% every 10 points | 99/168 +0.08 | 7/18 −0.39 at 20% and 50% |
| Space every selection | 20–50% every 10 points | 111/168 +0.56 | 1/18 −1.45 at 20% and 50% |
| Cap per region | 20% and 50% | 67/84 +2.51 | 2/18 −2.67 |
| Cap covered targets only | 20% and 50% | 69/84 +3.24 | — |
| Positive square | 20–50% every 10 points | 68/168 −0.26 | — |

The cap on covered targets alone gained +0.43 over disagreement at the two pilot rates, winning 53/84. The predeclared validation screen did not support promotion. For 50% noise, the [share with a nearby conflicting observation](guard_conflict.csv) dropped from 82.18% to 2.63% with spacing, averaged over the MLP budgets and three banks. This helped MLP relative to disagreement, yet it left a large gap against the references. Disagreement dropped to 51/168 (−3.02) when the best reference also included Netta's AUM-retained subset evaluated with 1NN. None of these NPC comparisons evaluate its native classifier. On asymmetric 20–50% noise, disagreement won 112/168 (+0.88), halving 80/168 (−0.25), spacing 67/168 (−0.46) and positive square 79/168 (−0.04).

## Human annotations

The CIFAR-100N comparison uses the same official human fine labels indexed by original training image, with the full clean vector verified against the bank before subsetting, and clean test labels. The comparison covers both CIFAR-100 BYOL and SimCLR. Against the three families at 1NN, Positive square won 17/28 (+0.12), disagreement 25/28 (+1.36), halving 19/28 (+0.51), spacing 24/28 (+0.79) and capping covered targets 25/28 (+1.63). Positive square won 6/28 (−0.78) at MLP. Extra encoders are available separately. The fixed human vector is a single observation per image.

## Reproduction

Use the existing pinned bank setup in [README](README.md) and [label validation](../../human_grid/prepare_labels.py). Work from this directory. For the 1NN and neural scores, verify the saved order and membership digests. No external annotation service is used. The CPU fits are cached under each bank by method and matched membership. Commands depend on the original large feature banks and the existing reference orders.

~~~sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python angular.py byol simclr imagenet50 lock valid_byol valid_simclr valid_imagenet50 rank
python angular_score.py report
python angular.py barlow moco lock_extra
python angular_score.py extra
for bank in byol simclr imagenet50
do
    for shard in 0 1
    do
        python angular_score.py "$bank" "$shard" 2
        python angular_score.py positive "$bank" "$shard" 2
    done
done
python angular_score.py neural
python evidence_interval.py angular
python revisit.py byol simclr imagenet50 lock valid_byol valid_simclr valid_imagenet50 rank
python revisit.py full_byol full_simclr full_imagenet50 full_lock
python revisit_score.py byol simclr imagenet50 summary
python revisit_cpu.py byol simclr imagenet50 pc_byol pc_imagenet50 report
python revisit_score.py mlp
python visit_limit.py byol simclr imagenet50 lock
python limit_check.py byol simclr imagenet50 rank score fit_byol fit_simclr fit_imagenet50 neural
python center_guard.py byol simclr imagenet50 lock valid_byol valid_simclr valid_imagenet50 rank
python center_guard.py more_byol more_simclr more_imagenet50 more_lock
python guard_score.py score fit_byol fit_simclr fit_imagenet50 neural
python revisit_report.py
python test_revisit.py
~~~

The earlier fresh-draw U-Herding array is separate. It could not be refreshed while Phoenix was unreachable. No unverified results enter these totals.
