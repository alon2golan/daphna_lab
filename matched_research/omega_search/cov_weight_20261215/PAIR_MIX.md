# Learning how much each similarity should count

## Motivation

The [agreement check](agreement_audit.py) examines every unordered pair in the existing Immediate discount history at 200, 500, 1,000 and 1,400 labels. At 1,400 clean labels and graph overlap in [0.4,0.6), the actual fraction sharing a label was 25.4% on CIFAR-100 BYOL, 34.5% on CIFAR-100 SimCLR and 23.6% on ImageNet50. The mean overlap in the three bins was about 0.5. Overlap measures direction, and interpreting it as a probability can be misleading. Can the observed labels tell us how to combine two measures of similarity instead?

## Before scoring

Use [Immediate average overlap](VOTE_OVERLAP.md) with graph overlap q_ij=(z_i dot z_j)^2 and feature overlap r_ij=(f_i dot f_j)^2. As there, z is the unit graph direction and f is the centered unit training feature. Use the identical three-ball shared-vote kernel K, all labels, both evaluation heads and the same budget, pool, features, seed, batch size and ordering. Every selection, including pending ones, updates b_j=max K_sj and the support count in the weight. Greedy gain is sum_j omega_j max(0,K_ij−b_j).

    omega_j = 1 / (1 + sum_s [a q_sj + (1−a) r_sj])

The parent uses a=1/2 at every step. Both new arms use this value for their first 100 choices. After each batch use all unordered pairs of images with labels already received. Set h_ij=1 if their observed labels agree and zero otherwise. Recompute one number a. Do not change either similarity or train a new classifier. Held-out labels, true noise level, and annotations of the pending batch are unavailable.

* Pair gap. Let g_q be the mean of q among same-label pairs minus its mean among different-label pairs, clipped at zero. Define g_r similarly. Use a=g_q/(g_q+g_r).
* Pair correlation (primary). Choose a in [0,1] to maximize correlation of the mixture with h on the same pairs. Let V be the 2 by 2 covariance of (q,r) and d their covariance vector with h. Check 0, 1, and the graph fraction of V^−1 d when both coefficients are positive. By Cauchy–Schwarz in the V inner product the interior optimum has this direction. A nonpositive coordinate forces a boundary maximum when a positive correlation is possible. Give the two similarities equal weight if the pair labels never vary, neither similarity has positive covariance or V is singular. The implementation also handles an exact tie at the endpoints by keeping 1/2 when both similarities are identical.

The gap rule uses the direction of the nonnegative part of d directly since Cov(q,h)=P(h=1)P(h=0)g_q before clipping. Both rules are unchanged if all entries of d are multiplied by the same positive number. Under independent symmetric noise with label-change probability eta and C classes, write t=1−eta C/(C−1). Then E[h_observed | h_true]=t² h_true+(1−t²)/C. This follows by taking the dot product of the two noisy class distributions. For fixed pairs chosen independently of corruption, the population covariance d is scaled by t² and V is unchanged. This is a motivation, not a robustness theorem for the adaptive algorithm. Ratios of sample covariances, human labels and selection dependent on earlier noisy labels need not obey this identity.

Combining similarities with label agreement is related to [Cortes, Mohri and Rostamizadeh](https://jmlr2020.csail.mit.edu/papers/v13/cortes12a.html). Here we use the off-diagonal pairs with ordinary scalar mean removal, change the denominator of the target weight online and keep the coverage kernel fixed. No claim of priority for alignment or kernel learning.

## Protocol

Replay all 2,000 selections of the equal mixture on the three primary banks. Freeze both new paths for clean labels on those banks and the two fixed CIFAR-100N conditions before scoring. Verify all annotation vectors and memberships. Use the official human vector after comparing the entire clean vector to the training bank, and the original clean test targets. No first-batch advantage over the parent is possible. Primary endpoint is clean 1NN at 100 through 1,400 by 100, with extension to 2,000. For any passing rule require 12/14 strict wins and +0.50 percentage point mean against the strongest of both U-Herding controls, MaxHerding and the fixed ProbCover settings on each bank. Verify the effect vs the exact fixed mixture and graph-only controls. Include NPC separately. Test the primary on the 300-epoch CPU MLP through 1,400 if it improves on the fixed mixture in every clean validation bank or meets the clean criterion on the original test data. Evaluate symmetric 20% and 50% if clean or both human banks pass. These comparisons share validation and test sets with earlier experiments.

## Measured results

In [coverherding ablation](http://127.0.0.1:18510/coverherding-ablation) choose **Support normalization → Learning the mix → Scorecard**. The initial comparison under **Accuracy vs. reference** is the fixed 50/50 mix. The strongest three at each budget include MaxHerding, both classifier-driven U-Herding controls and the measured fixed ProbCover radii. These tables are for 1NN throughout. The first budget is an enforced tie against the fixed mixture. All three 2,000-pick parent replays matched. The order list was frozen under SHA-256 d04fadb1fec1c020b1aec05ebad8306fd09b63f5cd2a89820247051eecac7542.

| Clean bank | Pair correlation vs. best three | vs. 50/50 | Pair gap vs. best three | vs. 50/50 | Learned graph shares |
|---|---:|---:|---:|---:|---:|
| CIFAR-100 BYOL | 10/14 +0.314 | 2/14 −0.231 | 11/14 +0.477 | 3/14 −0.068 | 18.7% / 65.0% |
| CIFAR-100 SimCLR | 14/14 +0.807 | 4/14 −0.036 | 14/14 +0.860 | 8/14 +0.016 | 26.6% / 57.4% |
| ImageNet50 BYOL | 13/14 +0.791 | 5/14 −0.003 | 11/14 +0.666 | 2/14 −0.129 | 31.9% / 83.4% |

Each cell reports strict wins and mean gains in accuracy points at 100 through 1,400, including ties and losses. Graph shares average the 13 learned coefficients used before reaching 1,400. Pair correlation won 37/42 (+0.637) against the three families but only 11/42 (−0.090) against its direct parent. Pair gap won 36/42 (+0.668) and 13/42 (−0.060), respectively. Compared with the graph-only Immediate discount the gains were +0.038 and +0.068. Pair correlation also lost 0.034 points on the SimCLR validation split vs the fixed mixture. We stopped before the MLP and synthetic checks. The coefficient change does not explain the original advantage.

For the separate human-noise controls, Pair correlation won 21/28 (+0.333) against the three families and 16/28 (+0.102) against the parent. Pair gap won 17/28 (+0.234) and 16/28 (+0.003), respectively. These are repeated budgets from one seed. This study does not establish a transferable advantage.

## Reproduction

Use the same data, local environment and order archives as [the earlier coverage studies](MASS_SHRINK.md).

```sh
set -e
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python agreement_audit.py
for bank in byol simclr imagenet50; do
    python pair_mix.py "$bank" clean
    if [ "$bank" != imagenet50 ]; then python pair_mix.py "$bank" cifar100n; fi
done
python pair_mix.py lock
python scarce_score.py pair_mix score
python test_pair_mix.py
```
