# How much of a neighboring vote should count?

Use the previous clean-radius choices for **both arms** on every feature bank. CIFAR-100 BYOL 0.60, SimCLR 0.65, ImageNet50 BYOL 0.85. These were selected on the clean test set. This is an exploratory follow-up to the existing 0.65 BYOL experiments. Keep the first 100 labels from the corresponding plain ProbCover. Freeze one order per rule for all conditions, checked with all fixed noise vectors and the official human vector on CIFAR. Use no labels, validation queries or test examples for selection. Primary comparison is clean cosine 1NN. Count wins across 100 to 1,400 by 100 against the per-budget stronger of both plain ProbCover radii, MaxHerding and both U-Herding runs. Compare with NPC separately. A goal of 12/14 and +0.50 pp on *each* bank. No best-per-bank combination.

Define N_j to contain image j and its 13 closest other training images. Write d_t for the number of neighborhoods containing t. Under the earlier spread rule, each t within a candidate ball splits one vote equally among neighborhoods containing t. Thus the affinity F_ij is the sum of 1/d_t over t in B_i intersect N_j, and the sum over j is exactly the ball size. Use ordinary MaxHerding greedy gains on F, replacing just the binary affinity of ProbCover. All affinities are rounded to multiples of 1/100000. Compare these changes independently.

* Keep F and add one direct vote A_ij for the original ball. This splits the initial credit equally between ordinary and shared votes.
* Keep F and change only the target weight to the reciprocal square root of the total possible shared credit W_j = sum over t in N_j of 1/d_t. This shrinks the impact of outliers without giving every neighborhood identical mass. Compare to full normalization by W_j.
* Cap the shared credit at 1, the largest amount an original target could contribute.

## Why a vote can help

Let S be the selected images, A the binary [ProbCover ball](https://arxiv.org/abs/2205.11320), and P(t,j) = 1[t in N_j]/d_t. Each row of P sums to one. With F = AP the objective is the usual [maximum coverage of each target](https://arxiv.org/abs/2407.12212), applied to a new, generally asymmetric similarity. Define

* U_j = sum_t P(t,j) max_{i in S} A(i,t), the vote collected by *all* selected centers together.
* M_j = max_{i in S} sum_t P(t,j) A(i,t), the vote the best *one* of those centers earns.

Taking the maximum before the sum gives U_j ≥ M_j. Summing U_j across j recovers the number of images covered. Therefore the sum of M_j equals ordinary coverage **minus** the sum of U_j − M_j. Each difference is zero if one selected ball covers all covered contributors in this target neighborhood. The rule prefers neighborhoods one image can represent. The identity holds for unrounded credit. The actual selector rounds F at five decimals to make tie resolution reproducible. The objective is monotone submodular since the marginal increase for any target is the positive part of F(i,j) minus its current best credit. Increasing the selected set cannot increase that marginal. This observation is about the surrogate objective and implies no guarantee on classification accuracy. This application of local sharing needs a novelty review.

[Measured on the training pools](spread_geometry.csv), 100–1,400 in increments of 100. The table compares the two methods' actual ordered histories, with objective values divided by pool size and expressed in points. Lower split cost indicates fewer neighborhoods divided between centers.

| Bank | Change in raw coverage | Change in split cost | Change in shared objective |
|---|---:|---:|---:|
| CIFAR-100 BYOL | −0.55 | −1.10 | +0.56 |
| CIFAR-100 SimCLR | −0.78 | −1.45 | +0.67 |
| ImageNet50 BYOL | −1.46 | −2.74 | +1.28 |

## Clean results

These are 1NN percentage points averaged over the first 14 budgets. Paired intervals use [5,000 bootstrap resamples](spread_uncertainty.csv) of the original test images within each class, keeping all nested budgets and both arms together. The interval applies only to the fixed parent comparison conditional on the measured orders. Tuning, pool or representation uncertainty and searching across methods are outside its scope.

| Bank | vs paired ProbCover | 95% interval | vs strongest without NPC | also include NPC |
|---|---:|---:|---:|---:|
| CIFAR-100 BYOL | 4/14, −0.19 | [−0.44, +0.09] | 3/14, −0.48 | 3/14, −0.67 |
| CIFAR-100 SimCLR | 13/14, +0.58 | [+0.25, +0.92] | 13/14, +0.56 | 13/14, +0.54 |
| ImageNet50 BYOL | 13/14, +1.35 | [+0.68, +2.04] | 13/14, +0.93 | 13/14, +0.93 |

The first 100 tied plain ProbCover throughout. At BYOL 0.60 the validation gain was +0.25 pp, the test gain was −0.19 pp. The SimCLR and ImageNet50 shared-vote orders replay the earlier fraction-conserve method exactly. Only CIFAR BYOL changed radius versus that earlier run. These two banks do not constitute new replications of that method. None of the controls or new weights passed on all three banks. See [all paired rows](spread.csv), [remaining weight](REMAINING.md), [best coverage](SHORTFALL.md) and [first-hit weights](WALK.md).

For each bank run spread.py BANK, remaining.py BANK, shortfall.py BANK, walk.py BANK and spread_cpu.py BANK. Use the same local environments as pilot.py and local_check.py. Then use the dashboard environment for spread.py report, and run spread_cpu.py report, spread_uncertainty.py and spread_geometry.py. The per-bank CSV files preserve the annotation digests and membership hashes. The small NPZ files contain only selected training indices. All axes use the original number of labels. No training annotations are uploaded by these scripts.

## All paired CPU checks

Each curve uses the original 300-epoch MLP with identical CPU settings and seed 0. The first batch and its score tie in all five conditions. Checkpoints are nested, 100–1,400 by 100. Each pair has the same training pool, annotation vector, test set and class count. Only the selected images differ. The [CPU table](spread_cpu.csv) is specific to the matched plain ProbCover comparator.

| Data | Feature bank | Clean MLP | Human MLP | Human 1NN |
|---|---|---:|---:|---:|
| CIFAR-100 | BYOL | 2/14, −0.26 | 4/14, −0.35 | −0.66 pp |
| CIFAR-100 | SimCLR | 8/14, +0.23 | 13/14, +0.80 | +0.53 pp |
| ImageNet50 | BYOL | 9/14, +0.41 | — | — |

The original three-budget screen overestimated the ImageNet50 MLP result. Across all 42 clean checkpoints the MLP won 19 with a mean gain of +0.12 pp. There is no general improvement for the MLP. Synthetic 1NN measurements cover the original four rates and two noise types with a single fixed draw for every geometry-only choice. There is no broad noisy-data win for Shared votes.
