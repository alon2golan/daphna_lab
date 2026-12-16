# Can we remove the adaptive coefficient?

On six disjoint half-pools, [Effective dimension](MASS_SHRINK.md) exceeded a fixed 50% correction by just +0.01 point on average. Check three elementary ways of combining the Immediate multiplier 1 with the Equal source multiplier 1/e. This changes only the source contribution to the same immediate target weight. Each rule gives a multiplier of one to an image with e=1.

* Arithmetic midpoint (primary), f=(1+1/e)/2. Average the two support counts.
* Geometric midpoint, f=1/sqrt(e). Split the multiplicative change equally on a log scale.
* Harmonic midpoint, f=2/(1+e). Average the two denominators. This caps the contribution from any narrow image at twice its original contribution.

Freeze the full-pool orders for all five banks before scoring, then evaluate all three rules on the same grid as the preceding study. Reproduce both previous parent paths (Immediate and Effective dimension). Choose the rule with the best minimum validation gain over Immediate discount on the primary three clean feature banks. Use cosine 1NN, budgets 100–1,400 with extension to 2,000. Promote a simplification only if it wins at least 12/14 and averages +0.50 point on each primary bank versus the strongest paper family, and the mean loss to Effective dimension is at most 0.05 on each. No new MLP if these conditions fail.

Separately rebuild all five selectors (both parents and the three variants) on the 25 historical 80% training subsets, regardless of the full-pool outcome. Verify each Immediate order against the earlier study. These pool comparisons include the fixed ProbCover controls, plain coverage with the three balls and unit-weight shared votes. No new U-Herding or Gaussian MaxHerding runs on the 80% subsets, so do not quote them as a comparison against all paper methods. Use the entire clean and synthetic 20–50% grid for each bank. Validate full clean CIFAR labels before applying subsets, include the fixed original-order human fine labels as a separate paired condition and keep the original clean test targets. No pool choices use the labels. The random subsets overlap and the test set is unchanged.

## Findings on the original pools

Both parent paths reproduced all 2,000 selections on all five banks. Training validation chose the geometric midpoint. Compared with Effective dimension it lost 0.122 points on clean CIFAR-100 BYOL, 0.012 on SimCLR and 0.054 on ImageNet50. The simpler arithmetic midpoint came closer but won 11/14 on BYOL (+0.4993), falling just short of both thresholds there. We retained Effective dimension and stopped this screen at 1NN.

| Weight | Clean | Symmetric 20–50% | Asymmetric 20–50% | CIFAR-100N |
|---|---:|---:|---:|---:|
| Effective dimension | 38/42 +0.671 | 63/168 −0.244 | 90/168 +0.066 | 17/28 +0.112 |
| Arithmetic midpoint | 37/42 +0.648 | 62/168 −0.258 | 85/168 −0.020 | 15/28 +0.166 |
| Geometric midpoint | 37/42 +0.608 | 56/168 −0.341 | 74/168 −0.116 | 14/28 +0.094 |
| Harmonic midpoint | 36/42 +0.562 | 65/168 −0.236 | 74/168 −0.082 | 14/28 +0.034 |

Each cell counts strict wins over the strongest of the same three paper families and gives mean change in percentage points across the three primary banks. Human labels apply to the two CIFAR banks only. The three new variants are compared on every 100 labels up to 2,000 in **Support normalization → Original pools → Fixed means**. These nested budgets and reused test images do not constitute independent evidence.

## Reproduction

Use the same environment and data as [the adaptive correction](MASS_SHRINK.md) and the five archived Immediate subset parents. The two groups of orders are locked separately. The test run checks exact agreement with the earlier Immediate and Relative occupancy controls. The subset scorer checks the Immediate memberships, label vectors and scores on the 25 smaller pools.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for bank in byol simclr imagenet50 barlow moco; do python mass_means.py "$bank"; done
for step in lock valid test; do python mass_means.py "$step"; done
python mass_means_score.py full
for bank in byol simclr imagenet50 barlow moco; do python mass_means.py small "$bank"; done
python mass_means.py small_lock
python mass_means_score.py subsets
python test_mass.py
```

## Related work

Graph coverage and greedy selection have precedents. [Rustamov et al., section 2.3](https://arxiv.org/pdf/2606.22002#page=4) constrain selection by each candidate’s class. That requires knowing its class before selection, so this study excludes that method from the matched comparison. The experimental question here is how to count selected examples in the support term when class information is unavailable.

## Rebuilt pools

All 25 rebuilt Immediate paths matched at all 1,400 positions. At each budget, **Best ball coverage** uses the maximum of historical and tuned ProbCover and unit-weight three-ball coverage. The 80% subsets do not have retrained U-Herding or MaxHerding references. Counts are paired wins over the five seeds and 14 budgets per bank. The figure and scorecard are under **Support normalization → 80% subsets**.

| Clean feature bank | Effective dimension vs best ball coverage | vs shared unit weight | vs Immediate discount | Pools with positive mean vs Immediate |
|---|---:|---:|---:|---:|
| CIFAR-100 BYOL | 60/70 +0.464 | 62/70 +0.848 | 26/70 −0.046 | 1/5 |
| CIFAR-100 SimCLR | 58/70 +0.688 | 50/70 +0.365 | 44/70 +0.099 | 5/5 |
| ImageNet50 BYOL | 66/70 +1.072 | 38/70 +0.067 | 49/70 +0.166 | 4/5 |
| CIFAR-100 Barlow Twins | 48/70 +0.408 | 63/70 +0.712 | 41/70 +0.090 | 5/5 |
| CIFAR-100 MoCo | 52/70 +0.296 | 42/70 +0.123 | 49/70 +0.099 | 5/5 |
| All | 284/350 +0.586 | 255/350 +0.423 | 209/350 +0.082 | 20/25 |

Average clean gains over ball coverage were positive in all 25 pools for Effective dimension, the arithmetic midpoint (+0.567) and geometric midpoint (+0.544). The harmonic midpoint (+0.503) improved 24/25. The average difference between Effective dimension and the arithmetic midpoint was +0.019. On the three primary banks alone Effective dimension won 184/210 (+0.741) against ball coverage. The small loss to Immediate discount on CIFAR-100 BYOL persisted. This limits the case for the adaptive multiplier by itself.

Across the five banks under synthetic symmetric noise, Effective dimension beat ball coverage in 761/1,400 (+0.115) and under asymmetric noise in 675/1,400 (−0.033). On fixed human CIFAR-100N it won 129/280 (−0.014). Each result uses the same paired annotation vectors as the original pools.
