# Does coverage already account for one representative?

## Protocol fixed before selection

Start from [Immediate discount](IMMEDIATE_RESULTS.md). Its gain for candidate i is the sum over targets j of max(0,K_ij−b_j)/(1+m_j). Here b_j is the largest coverage K_sj among selected images s, and m_j is the sum of their squared graph cosines p_sj=(z_s dot z_j)^2. The best center reduces the gain through b and its graph overlap reduces the weight again through m. A single example can sometimes do both jobs.

Replace the weight by 1/(1+m_j−r_j). Only r changes, everything else including the graph, same three balls, batched acquisition, pending updates, all observed labels and evaluation stays fixed.

* Exclude owner (primary). If b_j>0, subtract the overlap p_sj of the first selected center to reach that largest coverage. Otherwise subtract zero. This removes only the term from the exact image already setting the coverage threshold.
* Exclude strongest. Subtract the largest p_sj regardless of which image covers j. This gives one match a free pass, even if it lies outside the ball.
* Expected repeats. Subtract 1−product_s(1−p_sj). Under independent Bernoulli matches with success probabilities p_sj this leaves E[max(0,X−1)], where X counts matches. One uniform random threshold shared across all matches gives Exclude strongest instead. These are models of overlap, not calibrated probabilities.

With no selections r is zero. All discounts are nonincreasing. A new owner replaces the old owner, so its own overlap cancels and the old owner's overlap starts counting. If the owner stays, the new overlap counts in full. A new maximum overlap can grow by at most the new term. The probability of a first match increases by at most that term as well. Each gain therefore remains an upper bound for later steps in lazy greedy selection.

Reproduce all 2,000 parent indices on all five banks and lock the paths before scoring. The elbow and radii were explored in earlier work. This is a new exploratory check on reused data. Follow [the fixed-mean study](MASS_MEANS.md) for all labels, annotation checks and evaluation. Pair every CIFAR-100 condition with the official full-vector-checked CIFAR-100N human labels and evaluate on clean original test targets. One selection trajectory per bank and rule, reused under all labels. Use 1NN every 100 labels to 2,000. Compare every rule over 100–1,400 including ties against MaxHerding, full-pool U-Herding, published U where available, historical and tuned fixed ProbCover, Immediate discount and Effective dimension. Add NPC separately. To qualify, the same rule must win at least 12/14 with +0.50 points against the best paper family per budget and improve over Immediate on each of BYOL and SimCLR CIFAR-100 and BYOL ImageNet50. Check synthetic and human results separately. Pick one candidate by maximum worst-bank validation change from Immediate, breaking ties by mean then listed order. Run its paired MLP if it improves on all three validation banks or qualifies on test. Do not choose a different variant by bank or budget.

## Result

The validation winner was Expected repeats. Its mean changes against Immediate discount on validation were −0.146 on BYOL, −0.081 on SimCLR and +0.059 on ImageNet50. Parent replay matched all 10,000 positions across five banks. The pre-score order list had SHA-256 03eef1fbd5d567772ebe63700c0f918f67461e173c8a14d11e734a01e7ca2378.

| Weight | Clean | Symmetric 20–50% | Asymmetric 20–50% | CIFAR-100N |
|---|---:|---:|---:|---:|
| Exclude owner | 35/42 +0.413 | 75/168 −0.124 | 84/168 −0.075 | 18/28 +0.225 |
| Exclude strongest | 32/42 +0.443 | 58/168 −0.413 | 74/168 −0.195 | 18/28 +0.085 |
| Expected repeats | 38/42 +0.564 | 66/168 −0.283 | 84/168 −0.095 | 22/28 +0.402 |

Entries give strict 1NN wins and mean accuracy differences in percentage points against the highest of the three reference families at each budget. These are the same primary banks and 14 budgets as above. Human label comparisons cover both CIFAR banks. One synthetic draw per bank and rate was reused across methods. These budgets are nested, and their wins are descriptive.

| Clean bank | Expected repeats vs. strongest | vs. Immediate discount | Different images at 1,400 vs. Immediate |
|---|---:|---:|---:|
| CIFAR-100 BYOL | 12/14 +0.463 | 3/14 −0.109 | 32 |
| CIFAR-100 SimCLR | 14/14 +0.555 | 5/14 −0.112 | 42 |
| ImageNet50 BYOL | 12/14 +0.674 | 10/14 +0.114 | 42 |
| CIFAR-100 Barlow Twins | 8/14 +0.214 | 5/14 −0.049 | 30 |
| CIFAR-100 MoCo | 10/14 +0.259 | 11/14 +0.020 | 26 |

The two extra banks lack published U-Herding results. Across the three primary banks on clean labels the gain over the parent was −0.036 (18/42) and over Effective dimension −0.107 (17/42). Adding NPC to the three families gives 38/42 (+0.496), while using the best of seven ProbCover radii at every budget in the three-family comparison gives 32/42 (+0.422). None of the three variants improves the matched parent across banks. No MLP advancement. Keep the existing weight.

## Reproduction

Open [coverherding ablation](http://127.0.0.1:18510/coverherding-ablation) → **Support normalization → Original pools → Repeated support**. The Scorecard shows both the matched control and the strongest reference. The Pseudocode view has a numerical example. Use the [existing data and dependencies](MASS_SHRINK.md).

```sh
set -e
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python test_redundancy.py
for bank in byol simclr imagenet50 barlow moco; do python redundancy.py "$bank"; done
for step in lock valid test; do python redundancy.py "$step"; done
```
