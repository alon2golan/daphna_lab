# Does the symmetric-noise effect repeat?

Freeze before scoring new draws. No candidate selection per bank or setting. Repeat the two strongest ideas from the latest changes on 100–1,400 labels in steps of 100, keeping trajectories through 2,000. Use seeds 2026121601, 2026121602 and 2026121603 for new draws at symmetric 20%, 30%, 40% and 50% with the original generator. Keep the split, training and test features fixed. Use the same full annotation vector for all methods and both CIFAR encoders for a given rate and draw. Pair the official, fixed human labels once per CIFAR bank, replay their original memberships and report separately. Preserve all observations, including the first round ties and losses. Only the selection changes. Use the same all-label 1NN.

1. Relative votes against MaxHerding and against MaxHerding with plain disagreement, to isolate the denominator.
2. Closer disagreement and smoothing against their exact matched ProbCover and one another, to isolate smoothing.
3. Each against the maximum of MaxHerding and ProbCover at its original, previous and finer clean sweep radii per draw and budget. There are no new U-Herding or NPC acquisitions in this check. Results cannot establish an advantage over those methods.

Use the fixed clean-sweep radius for the closer rules. Average the three paired differences for each budget and rate before counting strict wins. Report the range of gains over the draws. Budgets share training examples and are correlated. Require 12 of 14 strict wins and 0.5 pp per bank and rate for a strong result. If smoothing changes neither generalization nor gain materially, retain the simpler disagreement rule. Previous single-draw results are exploratory. The classifiers, features and parent radii remain the same across draws.

## Results with the two geometric parents

Each fresh condition uses three full label vectors. The score is a strict win when the mean of three paired gains is positive at that budget. Take the stronger of MaxHerding and the fixed ProbCover controls **within each draw first**. The score includes all 14 budgets. MaxHerding is unchanged across draws. The two closer methods start from the matched ProbCover, which ties them at 100 and can lose to the stronger fixed radius. Hence at most 13 strict wins per rate are possible for those methods.

| Method, symmetric noise 20–50% | CIFAR BYOL | CIFAR SimCLR | ImageNet50 BYOL | All |
|---|---:|---:|---:|---:|
| MaxHerding · disagreement | 23/56 −0.71 | 33/56 +0.41 | 49/56 +4.41 | 105/168 +1.37 |
| MaxHerding · relative votes | 31/56 +0.40 | 44/56 +1.21 | 51/56 +5.16 | 126/168 +2.26 |
| ProbCover · closer disagreement | 46/56 +3.96 | 51/56 +2.70 | 52/56 +6.80 | 149/168 +4.49 |
| ProbCover · smoothed votes | 48/56 +3.89 | 50/56 +2.61 | 52/56 +6.73 | 150/168 +4.41 |

Smoothed votes met the threshold against these two parent families on all 12 bank/rate combinations with gains of 1.93–7.97 pp and 12 or 13 of 14 wins per combination. This is a narrow 1NN result. The simpler disagreement rule wins one fewer checkpoint overall but has the higher mean gain. Smoothing loses 0.08 pp in a direct comparison. MaxHerding's relative weight improves on its matched disagreement version in 146/168 comparisons (+0.89 pp) and on ordinary MaxHerding in 149/168 (+4.10 pp). It trails the closer rule.

The human vectors are unchanged. Against the same parents, smoothing wins 12/14 (+1.83 pp) on CIFAR BYOL and 13/14 (+1.98 pp) on SimCLR. All eight methods and controls reproduced their original human scores. Do not count this replay as a new independent draw. The [second classifier](NEIGHBOR_RADIUS.md) and [NPC controls](NOISE_TRANSFER.md) block generalizing the geometric-parent result to the broader benchmark.

Reproduce with fresh_gap.py byol simclr imagenet50, followed by fresh_report.py. See gap_repeat.csv, gap_repeat_scores.csv and gap_draws files. The [ablation page](http://127.0.0.1:18510/coverherding-ablation) under **Closer votes → Fresh draws → Scorecard** displays these results.

## U-Herding controls

The fixed human conditions are already assigned in the older control array and are shared. The 36 synthetic acquisitions for each U-Herding implementation are paired in Phoenix array 32982212 (indices 2–37, concurrency two) under cov_gap_u_20261216. No new clean test labels or features are transferred. The script controls/prepare_gap.py verifies 38 task digests against the actual new runs, then uses the existing pinned two-control worker with the new output directory, seeds and task limits. Run bash controls/sync_gap.sh when the cluster produces scores. Only complete pairs for every draw of a setting enter gap_u_panel.csv. Pending scores are excluded from every result above.
