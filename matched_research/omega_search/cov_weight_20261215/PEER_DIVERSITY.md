# Two random neighbors

## Plan

Both corrections won 39/42 clean 1NN comparisons but its change relative to Fixed mix was negligible and its ImageNet50 MLP comparison failed. Try a different target factor, starting at the simpler Fixed mix. Also isolate the factor on plain MaxHerding and tuned ProbCover. No classifier, target labels or test inputs are used for acquisition.

For image j, take its 13 closest other training images. Draw two different neighbors s,t uniformly. In a hypothetical one-hot class representation z, the squared graph cosine (z_sᵀz_t)² equals 1 if they have the same label and 0 otherwise. With our real unit spectral directions, use the mean over all 78 unordered pairs as a proxy q_j. Do not assume it is a calibrated class probability.

* More variety (primary). The expected number of distinct classes in the two neighbors under this model is 2−q_j. Multiply the parent weight by this number. Regions with different nearby classes can require more labels.
* More agreement. If we copy the first neighbor's label to the second, the expected number correct including the first itself is 1+q_j. This control favors regions in which one label could reliably cover both.

The same N eligible images, balls, graph, greedy gains, batch size, tie order and classifiers are kept within each comparison. The parent is Fixed mix, omega_j = 1/(1+sum_s[(z_sᵀz_j)²+(f_sᵀf_j)²]/2) where f is the centered unit feature and s includes pending selections. Start empty for this comparison and for plain ProbCover, whose parent weight is one. Also repeat ProbCover holding its first 100 fixed. For Gaussian MaxHerding use the original 100-label start required by the existing exact sparse cache. Never reset coverage. From label 101 onward only the new factor multiplies MaxHerding's unit weight. Replay all parent choices. The sparse heap must start with the correct weighted sums.

Use all five banks on Fixed mix. Use the three primary banks on plain MaxHerding and ProbCover. Freeze all orders before evaluation. Use the aligned training labels and clean test targets of [the original protocols](VIEW_VOLUME.md), all fixed symmetric and asymmetric 20–50% conditions and the official fixed human fine labels separately on every CIFAR bank. Always validate pre-subset clean order. Primary endpoint is clean 1NN at 100 to 1,400 by 100 with extension through 2,000. Compare against each direct parent as well as the per-budget best across MaxHerding, both versions of U-Herding, and the fixed ProbCover radii. Report NPC, radius sensitivity, and the wider comparison separately. Existing data were used during development. No independent confirmation claim.

For Fixed mix rank by worst validation change against its parent on the three primary banks, then mean change. Advance that rule to MLP if positive on each validation bank, or if it wins at least 12/14 against the three families with at least +0.50 mean points in each bank and improves over the parent on average in test. Advance a direct transfer to MLP only if it meets the same three-family test criterion or gains at least half a point in each bank over its own parent. Report the two alternatives even if neither improves accuracy.

## Results

The [Target priors panel](http://127.0.0.1:18510/coverherding-ablation) is under Support normalization. The validation winner was More agreement, by the minimum clean change over the three development banks. Primary results below are strict wins at 14 budgets per bank with mean change in percentage points. Best of three chooses the highest accuracy at each budget from MaxHerding, full-pool and released U-Herding, and the ProbCover controls. Only the clean BYOL and SimCLR CIFAR-100 and BYOL ImageNet50 banks contribute to the 42. The other two encoders are retained separately.

| Variant | vs. best of three, 1NN | vs. Fixed mix, 1NN | vs. best of three, CPU MLP |
|---|---:|---:|---:|
| Fixed mix | 37/42 +0.728 | — | — |
| More variety | 35/42 +0.549 | 7/42 −0.179 | — |
| More agreement | 39/42 +0.742 | 19/42 +0.015 | 20/42 −0.285 |

With the additional NPC control, More agreement wins 39/42 (+0.675) at 1NN. The wider reference including all paths reduces this to 34/42 (+0.383). With MLP it wins 16/42 (−0.101) against Fixed mix. The large headline gain over the three references comes almost entirely from the parent selector. Selecting different images is necessary but insufficient to demonstrate a better weight.

| Clean 1NN | vs. best of three | Paired 95% interval, reference reselected | vs. Fixed mix, 95% interval |
|---|---:|---:|---:|
| BYOL | 12/14 +0.561 | +0.226 to +0.846 | −0.096 to +0.121 |
| SimCLR | 14/14 +0.829 | +0.383 to +1.233 | −0.127 to +0.099 |
| ImageNet50 | 13/14 +0.837 | +0.106 to +1.397 | −0.229 to +0.303 |

The [2,000 resamples](peer_diversity_intervals.csv) retain each test image's predictions for all budgets and all selectors and resample within class. They condition on the training pool and earlier exploratory choices. No comparison of the new weight against its matched parent has a strictly positive lower endpoint on clean data. For 1NN More agreement won 67/168 (−0.200) on synthetic symmetric, 96/168 (+0.031) on synthetic asymmetric and 21/28 (+0.365) on fixed human labels vs. best of three. The human-label MLP result was 8/28 (−0.377).

Changing only the target weight on ordinary MaxHerding with a fixed first batch gave 27/42 (+0.24) vs. MaxHerding but just 3/42 vs. best of three. On ProbCover from empty it gave 17/42 (−0.02) vs. ProbCover. No direct transfer qualified for MLP. The [label audit](peer_diversity_audit.csv) uses post-selection training truth and shows a predictive but overconfident proxy. For example, the mean graph score over CIFAR BYOL exceeds 0.85 while actual agreement is below 0.60.

## Reproduction

Use the existing pinned features, annotations and libraries from the [study setup](README.md). Run from this directory. Use one BLAS thread per process. The common sparse greedy selector now initializes its heap with the actual initial weighted sum. The old all-unit shortcut would silently ignore the first nonuniform weights. Unweighted and unmodified mixed selections replayed exactly.

~~~sh
for bank in byol simclr imagenet50 barlow moco; do python peer_diversity.py "$bank"; done
for bank in byol simclr imagenet50; do python peer_diversity.py direct "$bank"; done
for phase in lock valid test; do python peer_diversity.py "$phase"; done
python peer_trials.py
python peer_intervals.py
for bank in byol simclr; do python peer_diversity.py fit "$bank" 0 1; done
for index in 0 1; do python peer_diversity.py fit imagenet50 "$index" 2; done
python peer_diversity.py mlp
~~~

The [mixed](peer_diversity_lock.csv) and [direct](peer_direct_lock.csv) manifests cover 42 orders. The [common comparison](peer_comparison.csv) adds the path, noisy target and prior volume controls. It can be regenerated after the other two studies finish.
