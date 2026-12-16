# How many images can still change a prediction?

Start from the [strictly closer disagreement](NOISE_TRANSFER.md) selector, originally derived from fixed-radius ProbCover. Hold constant all 13 neighbor votes, eligibility, tie breaks, first 100 ordinary ProbCover images, 100-label batches, and cosine 1NN using every observed label. The only new component is the factor applied to disagreement. This is a two-component difference from ordinary ProbCover, which covers each target once over the entire history and uses unit weights.

For target j, d is its original ball size including itself. At the start of a batch, m is the count of images in its ball closer than j's current closest labeled representative. When the representative is outside the ball m=d. Restrict to unlabeled targets. D counts how many of the 13 provisional votes disagree with that representative's observed class. Use the same strict comparison as the selector, with the existing floating point tie rule.

* Available fraction. D m/d. A uniformly sampled member of the original ball could replace the current prediction with probability m/d, so scarce opportunities receive less weight.
* Equal contribution. D d/m when m>0, otherwise zero. Each target contributes total D d across its m eligible candidates at the start of a batch, exactly matching its total if all d candidates were eligible. It protects targets with few remaining opportunities.

Neither identity is a guarantee about a greedy choice. A selected center uses up each of its eligible votes once within the batch. Rerank after each choice. Never request a second annotation or remove a label. Weights are rounded to five decimals.

Run both plus a replay of Disagreement and the original PC on all five banks. Freeze all orders before test scoring. Rank changes by worst validation improvement in symmetric 20–50% vs Disagreement across the three primary banks, then average improvement. Check all budgets 100–1,400 with extension to 2,000, separately for clean, synthetic symmetric, synthetic asymmetric and fixed official CIFAR-100N on every CIFAR bank, aligned before subset selection using the full clean train vector. Evaluate only against the clean test vector. Confirm a candidate only if it beats the strongest of the three families on at least 12/14 with +0.5 pp in each bank and rate, and improves over the parent. Treat comparisons as exploratory under the existing fixed noise draws and reused radius sweep. Include NPC and the broader controls separately.

## Is the bottleneck the starting batch?

The first 100 ordinary PC images gave clean cosine 1NN accuracies 43.48, 35.38 and 71.52. The [fixed mix](VIEW_AVERAGE.md) starts at 46.82, 37.18 and 69.08 on BYOL, SimCLR and ImageNet50 respectively. This motivates a specific follow-up after observing the first study. It might help early on CIFAR and hurt ImageNet. Freeze a two by two study on all five banks and conditions. Match Disagreement against the identical method initialized with the fixed mix first 100. Repeat the comparison for Available fraction, which won the validation comparison of the two new weights. Match the two weights within each start. Use no adaptation by feature bank, noise rate or budget. Reuse the all-PC controls verbatim and replay them. Keep both starts even if neither improves mean accuracy. Require the same 12/14 and half-point primary criterion as above, and report the more stringent NPC comparison separately. Analyze all 20 budgets, including the fixed human annotations separately.

## Repeatability protocol

The mix start with unchanged Disagreement reached 150/168 on the original symmetric draw. Before measuring other draws, repeat all four cells on the two archived draws with both U-Herding orders and NPC. Pair within draw and budget before counting wins on the mean paired change. Also check the three December 16 draws separately against the two geometric families only. No U-Herding or NPC scores will be borrowed across draws. Use the same seed and budget grid for all methods. Repeat the fixed human-label check separately and count it once. These are previously used draws and a robustness check, with no new tuning.

## Classifier check

The descriptive average of three matched draws clears 12 of 14 and half a point in every primary bank and symmetric rate for the two mix starts. Test whether the effects also transfer to a 300-epoch MLP on the original 400, 800 and 1,400 grids for 20% and 50% noise, plus both human-label banks. Include the previous unmodified Disagreement and PC controls from the matched CPU screen, both U-Herding protocols, and MaxHerding. Keep the fixed human labels separate. This is a diagnostic, not a full-curve neural result.

## Findings

Open [coverherding ablation](http://127.0.0.1:18510/coverherding-ablation) → **Support normalization → Target priors → Disagreement · noisy labels**. The curves and main scorecard use the original annotations. The repeat table uses the selected bank and all symmetric noise levels. In Accuracy vs. reference, compare Mix start · disagreement to Disagreement for the first-batch change, or Mix start · available to Mix start · disagreement for the new multiplier alone.

### Symmetric 20–50%, cosine 1NN

The strongest of the three is the highest accuracy at each budget in each draw among MaxHerding, published and full-pool U-Herding, and the fixed ProbCover controls including the previously tuned radius. Each of three banks and four rates contributes 14 budgets from 100 to 1,400. The combined comparison first computes the paired gain within each draw, then counts a win only where the mean gain is positive. The two repeat draws had already been used in earlier research. The combined comparison is descriptive.

| Rule | Original vs. three | All three draws vs. three | All three draws vs. Disagreement | Add NPC to the reference set |
|---|---:|---:|---:|---:|
| Disagreement | 140/168 +3.318 | 149/168 +3.493 | — | 54/168 −2.879 |
| Available fraction | 142/168 +2.760 | 149/168 +2.928 | 46/168 −0.565 | 53/168 −3.444 |
| Mix start · disagreement | 150/168 +3.446 | 156/168 +3.512 | 83/168 +0.020 | 59/168 −2.860 |
| Mix start · available | 149/168 +3.119 | 157/168 +3.144 | 59/168 −0.348 | 59/168 −3.228 |

Equal contribution failed the initial screen at 48/168 (−0.535). Giving a large weight to nearly exhausted regions is risky. The best mean comes from Mix start · disagreement. Its gain over changing nothing in Disagreement averages just 0.020 points. The new weight with the mix start wins one additional budget but loses 0.368 points to the identical start without the weight. There is no evidence here that the extra complexity is justified on average. NPC in this table is the 1NN classifier on the AUM-retained subset. This is a stricter comparison for an all-label method. There is no comparison with NPC's native classifier here.

| Mix start · disagreement, all three draws | 20% | 30% | 40% | 50% | Mean gain |
|---|---:|---:|---:|---:|---:|
| CIFAR-100 BYOL | 12/14 | 13/14 | 13/14 | 13/14 | +3.762 |
| CIFAR-100 SimCLR | 14/14 | 14/14 | 13/14 | 12/14 | +2.107 |
| ImageNet50 BYOL | 13/14 | 13/14 | 13/14 | 13/14 | +4.668 |

The minimum mean advantage in these 12 cells is +1.777 points. The original draw has three 11/14 cells, so the criterion is not met for every individual draw. On the two additional fully paired draws the result is 155/168 (+3.545), including an 11/14 cell on SimCLR at 40%. Their mean difference vs. unchanged Disagreement is −0.035. The three other draws give 145/168 (+4.451) vs. the maximum of MaxHerding and ProbCover, −0.034 vs. unchanged Disagreement. Neither U-Herding nor NPC was available for those three. The fixed human vector matches the first study exactly and is counted once.

### Other settings, original annotations only

| Rule vs. best of three, 1NN | Clean | Asymmetric 20–50% | CIFAR-100N |
|---|---:|---:|---:|
| Disagreement | 3/42 −1.667 | 112/168 +0.881 | 25/28 +1.358 |
| Available fraction | 7/42 −1.253 | 121/168 +1.267 | 25/28 +1.540 |
| Mix start · disagreement | 5/42 −1.610 | 121/168 +1.157 | 27/28 +2.025 |
| Mix start · available | 6/42 −1.457 | 121/168 +1.240 | 27/28 +1.645 |

### Does the improvement transfer to MLP?

These results use the same observed labels and same selector as cosine 1NN at the three diagnostic budgets of 400, 800 and 1,400. Each classifier is compared against the strongest measured reference with that classifier. Symmetric rates are 20% and 50%. The MLP uses 300 epochs and the same training and validation procedure for every arm. [Full paired scores](available_mlp.csv) and [gains](available_mlp_summary.csv) are separate from the full 1NN curves.

| Rule | Symmetric 1NN | Symmetric CPU MLP | Human CPU MLP |
|---|---:|---:|---:|
| Disagreement | 14/18 +3.167 | 0/18 −4.093 | 1/6 −2.318 |
| Available fraction | 16/18 +3.279 | 3/18 −1.451 | 2/6 −0.058 |
| Mix start · disagreement | 18/18 +3.891 | 1/18 −3.084 | 1/6 −2.015 |
| Mix start · available | 17/18 +3.203 | 6/18 −0.662 | 2/6 −1.153 |

The availability factor improves MLP on 17/18 symmetric points (+2.422) vs. the same mix start. It still loses to the best reference on average. A closer image can replace the nearest neighbor immediately. Both nearby annotations still enter MLP training. The prior [conflict diagnostic](HEAD_CHECK.md) is consistent with this difference but is not a causal explanation.

### Control audit

* The archived long-budget ImageNet50 ProbCover order duplicates the 0.85 radius. We retained it, added the native order from the earlier split archive and included the 0.825 sweep winner. The native control never exceeds the three-family maximum on the original 14-budget grid. We recomputed the repeat table with all three. The separate native MLP fits are included as well.
* [U-Herding replay audit](available_published_replay.csv) checks the annotation digest and the labeled set at every budget. The published-margin rerun differs from the historical archive for ImageNet50 at 50% symmetric noise from 800 through 1,400. At 1,400 their respective 1NN scores are 41.20% and 41.64%. The original full 1NN chart keeps the archived U-Herding scores. The MLP chart and its own paired diagnostic use the rerun order for both heads. The original order file could not be retrieved from Phoenix during this check. Both orders use the same annotation digest. There is no substitution for an unmeasured MLP point.
* The original 1NN panel includes five banks through 2,000. The repeat and neural checks use the three named banks only. Without replication on fresh training pools, the reused radius sweeps and repeated analysis of overlapping budgets preclude a general SOTA claim.

### Reproduction

Run with the existing pinned inputs, graph caches, draw files and frozen orders. The original controls are checked against the exact sequence of 2,000 images before test scoring. The synthetic replays require the archived label files and order receipts listed by fresh_inputs.py. The two CIFAR-100 feature banks repeat the official fixed human-label alignment check before any subset indices are used.

~~~sh
for bank in byol simclr imagenet50 barlow moco; do python available.py "$bank"; done
python available_score.py valid
python available_score.py test
for bank in byol simclr imagenet50 barlow moco; do python available_start.py "$bank"; done
python available_start.py score
for bank in byol simclr imagenet50; do
    python available_repeat.py "$bank"
    python available_replay.py "$bank"
    python available_cpu.py "$bank"
done
python available_replay.py report
python available_cpu.py imagenet50 native_pc
python available_neural.py
python peer_comparison.py
python test_peer_diversity.py
~~~

### Why 1NN and MLP moved in opposite directions

Run `python available_diagnosis.py` after `available_neural.py`. [The audit](available_diagnosis.csv) replays all 120 classifier pairs for five acquisition methods, checking every selected set and its observed-label digest. It reproduces 48 previous ProbCover and Disagreement checkpoints. The only access to true training classes here is retrospective.

Fix the first 100 images to the same mix start. Switching from Disagreement to Available fraction reduced the fraction of labeled images with a differently labeled neighbor in their ball from 75.32% to 62.12% on average across 18 symmetric-noise comparisons. Local conflicts fell and geometric test coverage rose at every checkpoint. MLP improved at 17/18 (+2.42 pp). These associations do not establish a causal mechanism for MLP.

The cosine 1NN change has an exact accounting. Count the fraction of test images whose nearest selected image has the correct true class, subtract those matching images whose annotation is wrong, then add back lucky guesses where the true class is wrong and the annotation matches the test target. All are fractions of the entire test set. The change is +0.8478 − 1.5456 + 0.0094 ≈ -0.688 pp. Accuracy lost to corrupted annotations increased at 17/18 checkpoints. With the human annotations, conflicts decreased 16.75 points, MLP gained 0.86 and 1NN lost 0.32.
