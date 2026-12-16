# Rank within a predicted class

## What prompted the test?

The [audit](spread_audit.py) checked all 560 memberships against the existing MLP and cosine 1NN score table. On clean ImageNet50, averaged over 400 to 1,400 labels, Immediate discount and published U-Herding cover similar numbers of effective classes (47.10 and 46.74, using the inverse sum of squared class proportions). But 88.7% vs 61.3% of their labeled images have the same label as their closest **other** labeled image. Their average centered cosine among within-class image pairs is 0.317 vs 0.170. Effective feature ranks are 128.6 vs 137.4. The published acquisition is worse for 1NN and better for MLP. The gap suggests checking within-class variety. The diagnostics are associations conditional on the selected sets. No hidden target labels are needed.

## Hypothesis and fixed choices

The [Calibrated margin](CONSENSUS.md) parent uses the same lab classifier and temperature as full-pool U-Herding for acquisition. The first batch of 100 is Immediate discount. Each later batch uses omega_j = u_j / (1+m_j), where u_j = 1−p_1+p_2 uses its two largest probabilities. As before m_j sums squared cosines in the graph directions of all selected images, including those still awaiting labels. The MaxHerding marginal, ball kernel, support updates, acquisition classifier, full eligible pool, tie handling and both evaluation heads remain fixed. Only the target multiplier changes.

For a target j let c be the classifier's current top prediction. Center eligible training features by their pool mean and scale each to unit length, giving x. Take all already labeled images whose observed class is c. Add j provisionally to that group. Compute the rank R_j of its distance from their new common mean, from 1 for the most central to n+1 for the most distant, and divide by n+1. An exact tie receives the larger rank. This does not query its label. For zero or one existing image all distances tie, so R=1. Larger values mean the classifier calls it c but we have few similar examples of c. The rank has no fitted scale. Compare the two fixed rules:

* **Margin times rank** (primary) replaces u_j by u_j R_j. Near-centroid examples get less influence even if the classifier is uncertain.
* **Class rank** uses R_j in place of u_j. Still use the same classifier prediction to assign c.

Because all x have unit norm, comparison with any observed s in class c is equivalent to comparing inner products with the sum of the other n−1 known images. The contributions of s and j against one another cancel. The group mean need not be rebuilt for every pair. The implementation treats differences below 1e−11 as ties. All labeled images are retained. Targets that are already labeled retain the same status as in the parent. The hypothetical addition still applies to every target.

Ranking a hypothetical new observation by its atypicality is related to [conformal prediction](https://cml.rhul.ac.uk/cp.html). [Corrigan et al.](https://proceedings.mlr.press/v128/corrigan20a/corrigan20a.pdf) studied conformal queries. [Zhang and Gong](https://arxiv.org/abs/2609.20248) use distance to the predicted class for object detection. [MaxHerding](https://arxiv.org/abs/2407.12212) and [U-Herding](https://arxiv.org/abs/2412.20644) motivate the coverage and uncertainty. We test a particular ranked multiplier in coverage. The selected data are adaptive and biased. No calibrated p-value, exchangeability, coverage guarantee or priority claim follows.

## Evaluation plan

Verify all five full 2,000-selection parent paths. Freeze ten new trajectories before evaluating. Score clean CIFAR-100 BYOL and SimCLR, clean ImageNet50 BYOL and the paired official fixed CIFAR-100N human labels separately on both CIFAR banks. Validate full-vector alignment before indexing. Test targets are original clean labels. Use all 14 budgets of 100 through 1,400 at steps of 100 for cosine 1NN and the unchanged 300-epoch MLP with seed 0. Report 1NN to 2,000 as well. The MLP checkpoint uses the lab's held-out clean validation labels, identically across arms. The acquisition classifier fits and temperature-calibrates only with acquired labels at an 80/20 split. No noise rates or new annotations enter the weight.

Require the same rule under the same evaluator to beat the strongest of MaxHerding, both U-Herding versions and the fixed ProbCover controls at least 12/14 times with a mean gain of +0.50 percentage point on each primary clean bank. Report the direct effect against Calibrated margin and differences vs Immediate discount separately. For the diagnostic, recompute same-class neighbor agreement and feature rank for the new selections. Advance a rule to 20% and 50% symmetric transfer if clean passes or the same gate passes on both human banks. Keep the existing NPC check with 1NN. Reuse of test sets makes this exploratory.

## Symmetric noise check

The Class rank variant without the margin cleared the 1NN clean gate. Keep that exact rule for the 20% and 50% symmetric checks on the three full pools. Use the same data, controls, one synthetic draw, pairing and checks as in [the earlier noise protocol](ENDPOINT.md). Check every 100 labels through 1,400 for 1NN and 400, 800 and 1,400 for MLP. If either evaluator beats the strongest three by at least 0.5 points in every bank-rate combination, with at least 12/14 1NN or 2/3 MLP wins and a positive average vs Calibrated margin in every combination, extend to 30% and 40%.

## Is the classifier necessary?

Class rank wins 39/42 clean 1NN budgets over the three families, but the change against Immediate discount is only −0.007 percentage points. Before applying the same rank to a different predictor, freeze two lower-cost variants. Use the identical shared-vote selector, first 100 labels, target rank, centered unit coordinates, tied-rank convention, pending updates, 100-label batches, full eligibility, label access and evaluation. Only the source of the predicted class c changes.

1. Nearest label. Use the class of the closest previously labeled image by the usual 1NN evaluation cosine on the original features. Break ties in favor of the first selected.
2. Class mean. Predict the class whose mean centered unit feature has the largest cosine with the target. Exclude classes with no observations. Ties use the first class ID.

Record training membership hashes, annotation hashes, 1NN validation scores and all 2,000 indices per bank and condition. Compare to neural Class rank as parent, Immediate discount and all three families. Reuse the above 1NN clean and human comparisons with separate figures. If either rule qualifies on clean 1NN across all three banks, advance both to MLP and that rule to the two synthetic endpoints. The study aims to remove the classifier training cost during selection. It leaves both evaluation heads unchanged.

## Results

In [coverherding ablation](http://127.0.0.1:18510/coverherding-ablation) select **Uncertainty weights → Class rank → Scorecard**. For the per-budget plots use **Accuracy vs. reference**. Select Calibrated margin to isolate the multiplier, Immediate discount to check whether the classifier is useful, and Best of three for the paper comparisons. Tables include all 14 budgets and count only strict wins. Each gain is the mean difference in percentage points.

| Clean data | Class rank, 1NN vs best of three | 95% interval | 1NN vs Calibrated margin | Class rank, MLP vs best of three | Margin times rank, MLP vs best of three | Different images vs parent at 1,400 |
|---|---:|---:|---:|---:|---:|---:|
| CIFAR-100 BYOL | 13/14 +0.515 | +0.169 to +0.784 | +0.739 | 11/14 +0.269 | 13/14 +0.565 | 346 |
| CIFAR-100 SimCLR | 14/14 +0.692 | +0.255 to +1.094 | −0.031 | 12/14 +0.814 | 12/14 +0.833 | 262 |
| ImageNet50 BYOL | 12/14 +0.571 | −0.169 to +1.163 | +0.397 | 1/14 −1.326 | 1/14 −0.386 | 568 |

Class rank beats MaxHerding, published U-Herding and full-pool U-Herding on all 42 clean 1NN comparisons (+3.149, +4.340 and +3.844 points respectively). Fixed ProbCover is harder. Class rank wins 39/42 (+0.593) against the strongest available family per budget, 38/42 (+0.525) after including NPC, 35/42 (+0.451) if the radius is chosen afresh at every budget, and 32/42 (+0.234) against the broader acquisition panel. Validation gives 42/42 vs the strongest family. The intervals resample 2,000 sets of class-stratified test images, keeping each image's predictions paired across all budgets and methods and choosing the strongest reference anew. They exclude training randomness and the search across many designs. The ImageNet50 interval includes zero.

Class rank gains +0.368 vs Calibrated margin (27/42) but loses 0.007 vs the simpler Immediate discount (18/42). Margin times rank wins only 20/42 (+0.083) under 1NN. Under MLP the totals are 24/42 (−0.081) for Class rank and 26/42 (+0.337) for Margin times rank. ImageNet50 neighbor agreement drops only from 88.7% to 87.3% with Class rank, compared with 61.3% for published U-Herding. This suggests that changing the multiplier left the selection concentrated in similar examples. The association alone does not explain the MLP gap.

The two cheaper prediction rules, Nearest label and Class mean, win 37/42 each (+0.457 and +0.466) on clean 1NN, missing the ImageNet50 target. On human CIFAR-100N they win 23/28 (+0.398) and 21/28 (+0.371). We stopped those two variants before training evaluation MLPs.

| Class rank, label condition | 1NN vs best of three | MLP vs best of three |
|---|---:|---:|
| CIFAR-100N human labels, both feature banks | 18/28 +0.265 | 10/28 −0.241 |
| 20% symmetric, all three banks | 11/42 −0.537 | 2/9 −0.967 |
| 50% symmetric, all three banks | 12/42 −0.429 | 4/9 −0.510 |

Including NPC reduces Class rank to 4/28 (−4.242) on human 1NN and 14/84 (−7.006) on synthetic 1NN. Neither evaluator passed the symmetric endpoint check, so no intermediate rates are inferred. One acquisition seed, one noise draw, overlapping budgets and repeated use of the test data limit these conclusions. Keep the clean 1NN result as a candidate. There is no case for replacing Immediate discount based on these results alone.

## Reproduction

Use the local environment, aligned labels and existing comparison data in [the original protocol](CONSENSUS.md). The order manifests are class_rank_lock.csv, rank_source_lock.csv and noisy_class_rank_lock.csv. All five parent trajectories matched the frozen 2,000 selections each. The last two commands also verify synthetic orders against the earlier acquisition controls.

```sh
set -e
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for bank in byol simclr imagenet50; do
    python spread_audit.py "$bank"
    python class_rank.py "$bank" clean
    if [ "$bank" != imagenet50 ]; then python class_rank.py "$bank" cifar100n; fi
done
python class_rank.py lock
python scarce_score.py class_rank score
python class_rank_intervals.py
for bank in byol simclr imagenet50; do
    for m in rank_only margin_rank; do python scarce_score.py class_rank "$bank" "$m" 0 1; done
done
python scarce_score.py class_rank mlp
for bank in byol simclr imagenet50; do
    python spread_audit.py class_rank "$bank"
    python rank_source.py "$bank"
    for condition in sym20 sym50; do python endpoint_noise.py class_rank "$bank" "$condition"; done
done
python spread_audit.py combine
python rank_source.py lock
python scarce_score.py rank_source score
python endpoint_noise.py class_rank lock
python endpoint_noise_score.py class_rank score
for bank in byol simclr imagenet50; do python endpoint_noise_score.py class_rank "$bank"; done
python endpoint_noise_score.py class_rank mlp
python test_class_rank.py
python test_temporal.py
```
