# Validation-only sensitivity to the radius

The original fixed radii favored ordinary ProbCover on a previous clean test sweep. Before scoring new radii, fix a new comparison. Test the two existing 13-peer rules with the identical radius as ProbCover at seven values, 0.55 to 0.70 in steps of 0.025 for every CIFAR encoder and 0.775 to 0.925 in steps of 0.025 for ImageNet50. Each grid includes the historical anchor. Check exact replay of all three original orders there. No change to any other component. Fix one order per rule for every condition. Keep the known class count, original held-out validation indices, eligible training pool and original clean test scores. Check the official fixed human vector against the entire feature bank before subsetting as usual.

Select a single radius per method and bank using the highest arithmetic mean of the original clean validation 1NN accuracy at budgets 100 to 1,400. In a tie take the smaller radius. Save choices before scoring the test examples. Compare each candidate with (1) ordinary ProbCover at precisely its radius, (2) ordinary ProbCover using its own validation choice, and (3) the stronger of both plus all the original controls at each budget. Preserve the original frozen results. Report the 1NN rule's test performance across all noise settings with no adjustment to the chosen radii. These validation labels are external to the active budget, so this is a sensitivity test and cannot justify an advantage without a validation set. Test labels have already been inspected in earlier work.

## What changed in the comparison

We found two stronger ProbCover settings in the finer clean test sweep. MoCo improved from 54.38% to 55.20% with 0.625 and ImageNet50 from 76.01% to 77.03% with 0.825. These are means over the 14 budgets. Each setting stays fixed when applying noise. They favor the reference because we inspected test results. We preserved the original candidate orders. On clean 1NN mutual neighbors went from 62/70 to **47/70** after strengthening only the reference. The original matched comparison to identical-radius ProbCover is 66/70 at +0.64 percentage points. Directed sharing wins 57/70 at +0.79 in that matched comparison.

For every budget compare to the strongest of MaxHerding, full-pool U-Herding and any of the original, earlier tuned and finer fixed ProbCover controls available for that classifier. A win is strictly higher accuracy. Average gains in percentage points count all 14 budgets, including losses. Clean data, original split and seed, same classifiers. No pooling of noise conditions or tuning by budget. MLP uses the 300-epoch CPU evaluator with all selected labels. The three MLP files have 672 fits in total including the human condition. The new 42 fits complete the two changed radii.

| Data and features | Directed 1NN | Mutual 1NN | Directed MLP | Mutual MLP |
|---|---:|---:|---:|---:|
| CIFAR-100 BYOL | 3/14 −0.34 | 7/14 −0.07 | 5/14 −0.17 | 7/14 +0.19 |
| CIFAR-100 SimCLR | 14/14 +0.59 | 14/14 +0.50 | 8/14 +0.34 | 13/14 +0.51 |
| CIFAR-100 MoCo v2+ | 6/14 +0.08 | 3/14 −0.39 | 8/14 +0.21 | 8/14 +0.04 |
| CIFAR-100 Barlow Twins | 10/14 +0.34 | 14/14 +0.53 | 7/14 +0.04 | 13/14 +0.50 |
| ImageNet50 BYOL | 13/14 +1.02 | 9/14 +0.36 | 2/14 −0.43 | 4/14 −0.64 |
| All five | 46/70 +0.34 | 47/70 +0.18 | 30/70 −0.003 | 45/70 +0.12 |

Adding NPC with its retained labels and released U-Herding where available gives 46/70 (+0.26) directed and 44/70 (+0.11) mutual on clean 1NN. Including the [six Fermat controls](FERMAT.md) as well gives 38/70 (−0.04) and 33/70 (−0.19). Those independent implementations use the older fixed radii. Published U is missing on MoCo and Barlow Twins. No single selector beats these comparisons on most budgets across all five banks.

| Noise against strengthened three | Directed 1NN | Mutual 1NN |
|---|---:|---:|
| Symmetric 20–50% | 123/280 −0.26 | 109/280 −0.30 |
| Asymmetric 20–50% | 161/280 +0.18 | 150/280 +0.02 |
| CIFAR-100N human | 23/56 −0.14 | 22/56 −0.13 |

The human condition also loses with MLP, 15/56 at −0.51 and 18/56 at −0.44 respectively. These are descriptive checkpoint counts on a single seed. Budgets share examples and the repeated CIFAR encoders share images.

## A separate validation-only choice

| Bank | Ordinary ProbCover | Directed | Mutual |
|---|---:|---:|---:|
| BYOL | 0.625 | 0.625 | 0.625 |
| SimCLR | 0.650 | 0.700 | 0.700 |
| MoCo | 0.625 | 0.625 | 0.625 |
| Barlow Twins | 0.650 | 0.675 | 0.650 |
| ImageNet50 | 0.850 | 0.850 | 0.850 |

The SimCLR choices for sharing are at the grid boundary. Clean 1NN with these choices wins 55/70 (+0.84) directed and 60/70 (+0.62) mutual over the identical-radius parent. Against validation-selected ProbCover alone the counts are 49 (+0.64) and 55 (+0.53). Against the strengthened three plus both of those parents they fall to 44 (+0.25) and 42 (+0.15). Adding the remaining controls gives 35 (−0.08) and 29 (−0.19). These values use the scorecard in radius_panel.py, including the stronger fixed-radius control.

## Reproduction

Run grid_validation.py on the five banks, then grid_eval.py lock to freeze scale_validation.csv before evaluation. The SHA256 is ee6383e99a0f5e62bab33d973288287397044a30491a0cf10ef3007b30473911. Run grid_eval.py for the banks, then grid_eval.py report. There are 105 orders with 20,580 test scores including 20 budgets through 2,000. The extra controls use size_study.py, averaged.py, exclude.py and peer_grid.py. See peer_scores.csv for per-bank diagnostics and scale_cpu.py for MLP checks. All CIFAR runs validate the full alignment of fixed human annotations and use clean test targets.
