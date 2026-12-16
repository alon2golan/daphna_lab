# How much should a vote affect an underrepresented direction?

The shared-vote family has an empirical tradeoff. Immediate support discount often improves clean nearest-neighbor accuracy. The feature uncertainty product, refreshed every 100 selections, improves clean MLP in several of the same settings. Isolating those two effects requires the same first selection and two matched parents. Test two simple changes in order. Keep the full three-ball kernel, weights and gain precision, annotation timing, consumption of all observed labels, 300-epoch CPU classifier and 1NN fixed.

1. Immediate product. Use the same feature-vote uncertainty u as the batch product. Let m be the sum of squared graph similarities with all selected images, including pending images. Change the denominator only, from support at the start of each batch to current support. Use u/(1+m). Relative to the other control, Immediate discount, the only change is the multiplier u. Uncertainty stays at one until labels arrive. Thus all first 100 indices must equal Immediate discount. Compare both parents separately.
2. Support-weighted uncertainty. Let s be graph support from completed batches only. Replace u by (1+s u)/(1+s). This is the weighted mean of a prior vote of 1 and s votes of u. In a region with s close to zero, trust the coverage criterion. In well represented regions, prefer genuinely uncertain targets. No new parameter. The direct control is Immediate product. The multiplier is frozen through the next 100 selections while the coverage denominator updates immediately.

Target clean data on the three primary banks and pair official CIFAR-100N on both CIFAR banks. Verify clean targets across all indices before subsetting for every run. Lock orders before examining validation. Use mean clean validation gain of 1NN and linear ridge across 100–1,400 against Immediate discount in the worst bank to choose one rule for 300-epoch MLP. Keep the choice even if that minimum is negative. Test both with 1NN. Compare to the strongest original reference at every budget, plus NPC and the same-kernel controls. The pre-existing criterion is 12/14 strict wins with +0.5 points per bank against the original three. A marginal change over the direct parent will be reported separately. This is an exploratory check on previously used splits.

If support-weighted uncertainty advances, also run its immediate product parent under MLP so the only component that differs in the comparison is the uncertainty multiplier. No hyperparameter or weight is chosen separately for individual banks.

The ten selection histories have manifest SHA-256 60b852391fb85b92c2e1f49912fbfa2ae4347934c6773ab2bda70c2aa9f44e0f. Before test scoring the immediate product won the validation screen with +0.403, +0.821 and +0.833 points on BYOL, SimCLR and ImageNet50. Support-weighted uncertainty gained +0.319, +0.593 and +0.802. Only the immediate product advances to the neural evaluation.

After the clean and fixed human test, extend the validation winner to all eight synthetic conditions per bank with the same label batches and 1NN. Retain the existing matched human pairs. Do not select per noise rate. The other arm remains a clean and human pilot.

The remaining 24 synthetic histories were locked under SHA-256 ac8c2b9e57fc9900bf328107e6e68077f504f12ed53885e0668dd6a781e511b5 before scoring. The reimplementation with constant uncertainty replayed all 2,000 Immediate discount choices exactly on every bank.

## What changed in test accuracy

Use [coverherding ablation](http://127.0.0.1:18510/coverherding-ablation) → **Vote uncertainty → Comparison → Immediate product**. Choose the dataset and noise. **Accuracy vs. reference** shows gains vs. the selected control. **Scorecard** compares the three primary feature banks. For the full rule and example see [the formula sheet](../../../vast_herding_dashboard_20261120/COVERHERDING_ABLATION.md).

The clean results use paired strict wins over the 14 budgets from 100 through 1,400. Gains are average differences in percentage points across all budgets. The reference families are MaxHerding, U-Herding and ProbCover. Take the maximum at each budget including earlier measured radii and, for 1NN, released U-Herding. The MLP uses the classifier-based full-pool U-Herding order and the same 300-epoch CPU fit on all selected labels.

| Clean data | Immediate product 1NN vs. three | MLP vs. three | MLP vs. Immediate discount | MLP vs. batch product |
|---|---:|---:|---:|---:|
| CIFAR-100 BYOL | 11/14 +0.32 | 7/14 +0.10 | 6/14 +0.02 | 7/14 −0.06 |
| CIFAR-100 SimCLR | 14/14 +0.78 | 13/14 +0.82 | 9/14 +0.22 | 4/14 −0.01 |
| ImageNet50 BYOL | 13/14 +0.66 | 7/14 +0.05 | 13/14 +1.21 | 8/14 +0.08 |

Across these three banks 1NN won 38/42 (+0.59) and MLP won 27/42 (+0.32) against the three families. Adding NPC with its AUM-retained set to the 1NN comparison gives 35/42 (+0.52). Relative to Immediate discount, adding the uncertainty term has a measurable benefit for the ImageNet50 MLP. Relative to the existing batch product, changing the refresh timing averages only +0.01 with 1NN and +0.001 with MLP. Most of the MLP benefit is already present in feature uncertainty. The support-weighted variant had clean 1NN results of 12/14 (+0.26), 14/14 (+0.77) and 12/14 (+0.77) against the strongest three. It did not win the validation screen. There is no broad state-of-the-art result.

Under symmetric 20–50% noise the immediate product won 113/168 (+0.44) at 1NN vs. the strongest three. Under asymmetric noise it won 102/168 (+0.23). With NPC included these drop to 48/168 (−5.90) and 51/168 (−1.46). Each rate uses a single fixed paired draw. Under human labels on the two CIFAR-100N banks, outcomes vs. the original three were 26/28 (+0.74) for 1NN and 16/28 (+0.33) for MLP. With NPC included, 1NN dropped to 5/28 (−3.77). This comparison uses NPC's observed retained set under 1NN. Its released classifier is outside this panel. Budgets are nested, and all datasets have been used for earlier studies.

The [1NN scores](supported_summary.csv), [synthetic comparisons](supported_extra_summary.csv) and [MLP comparisons](supported_mlp_summary.csv) report the individual noise values and references. For reproduction use the earlier [bank preparation](REVISIT_RESULTS.md) and the pinned label vectors. Only synthetic annotation vectors change across rates. The single checked human vector is shared across methods.

~~~sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python supported_votes.py byol simclr imagenet50 lock valid_byol valid_simclr valid_imagenet50 rank
python supported_score.py score
python supported_votes.py extra_byol extra_simclr extra_imagenet50 extra_lock
python supported_score.py extra
for bank in byol simclr imagenet50
do
    python supported_score.py "$bank" 0 2
    python supported_score.py "$bank" 1 2
done
python supported_score.py neural
python test_supported.py
~~~
