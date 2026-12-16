# Where should we average two views?

The [fixed 50/50 mixture](VOTE_OVERLAP.md) averaged a 0.73 point advantage over the strongest of the three reference families with 1NN, but missed the clean win-count threshold. Learning the coefficient from observed pairs did not beat that mixture. Here we move only the averaging operation. No labels enter selection. The three-radius shared kernel, full candidate pool, tie handling, updates after every selection, label budget and classifiers stay fixed.

For each target j, a_s is its cosine similarity to a selected center s in the graph coordinates and b_s is the cosine in the mean-centered unit features. Let A = sum_s a_s² and B = sum_s b_s². Compute the MaxHerding score sum_j omega_j max(K_ij − max_{s already selected} K_sj, 0). Pick the largest score and recompute the weights including that selection. Never use its unseen label. All variants start with weights of one.

* Fixed mix (control). Average squared similarities. omega = 1 / (1 + (A+B)/2).
* Joint cosine. Average the cosines first. omega = 1 / (1 + sum_s ((a_s+b_s)/2)²). This equals using squared cosine on concatenated unit vectors. Each support contribution falls by exactly (a_s−b_s)²/4 when the two views disagree.
* Separate discounts. Average last. omega = (1/(1+A) + 1/(1+B))/2. The increase over the fixed mix is (A−B)² / (2(1+A)(1+B)(2+A+B)). This gives more influence to targets well represented in just one view. The adjustment depends only on the total imbalance. Joint cosine also responds to conflicting views when both totals are identical.

An example with two selected images has a=(1,0) and b=(0,1). The baseline and Separate discounts give 1/2. Joint cosine gives 2/3. If a=b=(1,0), all three give 1/2.

Freeze all 15 paths before scoring on CIFAR-100 BYOL, SimCLR, Barlow Twins, MoCo and ImageNet50 BYOL. Match all 10,000 fixed selections. Use the primary three banks (BYOL, SimCLR and ImageNet50) for decisions. Rank the two variants by worst mean clean validation gain over the fixed parent under 1NN, breaking ties by average and then listed order. For every variant report 1NN for clean, symmetric and asymmetric at 20 to 50 percent, and the separate fixed human annotations on all four CIFAR banks. Verify clean vectors in full training order before indexing, using the same validation and test heads as [the weight study](MASS_SHRINK.md).

Evaluate 100–1,400 in steps of 100 with 1NN extension to 2,000. Require at least 12 of 14 wins and at least +0.50 mean points in each primary bank vs the strongest family at each budget. Advance the validation winner to MLP if it improves over the parent in each clean validation bank or passes that test criterion and improves over the parent on average. Check the wider controls and additional features separately. This is exploratory after repeated reuse of the test data.

## Result

All 10,000 parent decisions and all 980 parent scores and membership hashes matched. The order manifest has SHA-256 32877a14f5783e16ec5157474801a8ade21a1c13394f97527ce60455111df910. Joint cosine led on the worst validation bank, but neither variant beat the fixed mix across the three banks.

| Clean bank | Fixed mix vs strongest | Joint cosine vs strongest | Joint vs fixed | Separate discounts vs strongest | Separate vs fixed |
|---|---:|---:|---:|---:|---:|
| CIFAR-100 BYOL | 10/14 +0.545 | 10/14 +0.251 | −0.294 | 7/14 +0.071 | −0.474 |
| CIFAR-100 SimCLR | 14/14 +0.844 | 14/14 +0.728 | −0.116 | 14/14 +0.677 | −0.166 |
| ImageNet50 BYOL | 13/14 +0.794 | 13/14 +0.897 | +0.103 | 13/14 +0.831 | +0.037 |

Fixed mix wins 37/42 (+0.728 points) against the strongest family per budget. Joint cosine wins 37/42 (+0.625) but only 14/42 against Fixed mix. Separate discounts wins 34/42 (+0.527) and only 14/42 against Fixed mix. On symmetric noise they win 67/168 (−0.158) and 72/168 (−0.154) vs strongest respectively. On asymmetric they win 94/168 (+0.143) and 77/168 (+0.034). On human CIFAR-100N they win 11/28 (−0.099) and 15/28 (+0.053). No MLP follow-up for these rules.

For the full tables see [coverherding ablation](http://127.0.0.1:18510/coverherding-ablation) → Support normalization → Original pools → Two views. Open Accuracy vs. reference with Fixed 50/50 mix or Best of three. The scorecard includes the two extra banks without published U-Herding, the seven-radius sensitivity check, the wider comparison, and the comparison including NPC. All are cosine 1NN. The companion tables cover [feature covariance](VIEW_METRIC.md) and [volume corrections](VIEW_VOLUME.md).

## Reproduction

Use the data and local environment of [Effective dimension](MASS_SHRINK.md). Run all three screens in the order shown.

```sh
set -e
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for study in view_average view_metric view_volume; do
    for bank in byol simclr imagenet50 barlow moco; do python "$study.py" "$bank"; done
    for task in lock valid test; do python "$study.py" "$task"; done
done
python test_views.py
```
