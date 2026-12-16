# CovHerding with immediate discounts

Open [coverherding ablation](http://127.0.0.1:18510/coverherding-ablation) → **Shared votes + discount** → **Radius and weight**. Select **Three radii · immediate** or **Original radius · immediate** and open **Scorecard**. **Immediate checks** compares predictions on other splits. Use **Pseudocode** for the full selection rule. All exploratory changes remain on the ablation page.

## Claim supported by the main test

For clean cosine 1NN at 100–1,400 labels, three radii with an immediate discount beat the strongest of the three requested families at **38 of 42 budgets** on CIFAR-100 BYOL, CIFAR-100 SimCLR and ImageNet50 BYOL. The mean was **+0.60 points**. This includes published U-Herding on these three banks. The fixed reference envelope chooses the largest accuracy at each budget, including historical and stronger fixed ProbCover settings. Results are paired on the same data and labels. They do not establish a universal state of the art. The method was developed after many experiments on these test sets.

Each entry is strict wins out of 14 and the average gain in percentage points, including ties and losses. The two extra CIFAR feature banks have full-pool classifier U-Herding. Published U-Herding is only available on the three priority banks.

| Features | MaxHerding | Full-pool U | Released U | Tuned PC | Strongest three | With NPC | With per-budget PC tuning |
|---|---:|---:|---:|---:|---:|---:|---:|
| CIFAR-100 BYOL | 14 +6.00 | 14 +6.32 | 14 +6.24 | 13 +0.87 | 12 +0.57 | 12 +0.39 | 11 +0.45 |
| CIFAR-100 SimCLR | 14 +1.94 | 14 +2.17 | 14 +2.51 | 13 +0.70 | 13 +0.67 | 13 +0.65 | 11 +0.40 |
| ImageNet50 BYOL | 14 +1.53 | 14 +3.07 | 14 +4.29 | 13 +0.66 | 13 +0.56 | 13 +0.56 | 13 +0.52 |
| CIFAR-100 Barlow Twins | 14 +2.98 | 14 +2.82 | — | 8 +0.26 | 8 +0.26 | 8 +0.24 | 8 +0.20 |
| CIFAR-100 MoCo | 14 +1.87 | 14 +2.17 | — | 10 +0.27 | 10 +0.24 | 7 +0.12 | 8 +0.01 |

Tuned PC uses the single radius maximizing mean clean test accuracy over all 14 budgets on its seven-point grid. The values in row order are 0.600, 0.650, 0.825, 0.650 and 0.625. The last column instead takes the maximum of the three reference families and all seven PC settings separately at every budget. This retrospective ceiling uses more information than a usable acquisition rule. The column with NPC augments the three families with NPC's AUM-retained labels and the same 1NN head. It does not describe NPC's original neural classifier.

## What the change buys

Use the shared vote kernel in [the initial study](DIRECTION_RESULTS.md) with the same directed 13-neighbor graph. Before each selection update the target weight to 1/(1 + sum of squared cosine similarities between the target graph direction and every selected graph direction). Image features are visible immediately. The labels still arrive in groups of 100. For two near-identical graph directions with one already selected, the second has half the initial weight. Targets that are orthogonal to all selected directions retain full weight.

The three-radius kernel averages three nested ball indicators *before* the shared-vote transform and greedy maximum. It gives each pair credit proportional to the number of radii covering it. CIFAR uses 0.600, 0.625, 0.650 and ImageNet50 uses 0.825, 0.850, 0.875. Both are the middle three of the earlier grid. This grid was informed by previous test work. The controls are ordinary coverage using exactly those balls, then unit-weight shared votes, then the same discount refreshed only between batches. Against a plain ProbCover or MaxHerding baseline, the credit kernel and the target weights change. Against batch refresh, **only when the same weight is updated changes**.

| Bank | Vs. same balls, plain coverage | Vs. shared votes, unit weight | With matching coverage control | 95% interval | Validation split |
|---|---:|---:|---:|---:|---:|
| BYOL | 14 +0.81 | 12 +0.71 | 12 +0.53 | +0.22 to +0.82 | 10 +0.28 |
| SimCLR | 14 +0.86 | 9 +0.27 | 13 +0.61 | +0.28 to +0.94 | 9 +0.37 |
| ImageNet50 | 13 +1.40 | 4 −0.34 | 13 +0.50 | −0.17 to +1.19 | 13 +0.31 |
| Barlow Twins | 14 +0.63 | 12 +0.66 | 8 +0.24 | −0.12 to +0.61 | 12 +0.54 |
| MoCo | 11 +0.34 | 9 +0.17 | 8 +0.17 | −0.17 to +0.52 | 11 +0.27 |

The last three columns use MaxHerding, full-pool U-Herding, the fixed PC references and the matched coverage parent. Stratified paired intervals use 5,000 resamples of whole test images, preserving nested budgets. The winning comparator at each budget stays fixed. Intervals omit method selection uncertainty. The validation images were excluded from the training pool, but earlier work consulted them. ImageNet50 is a kernel gain. Its discount is worse than the unit-weight parent. The 100-label ImageNet50 result alone is 2.68 points below the matched envelope.

## What survives a change of classifier?

The same frozen prefixes, seed and labels were evaluated using the original 300-epoch CPU MLP. There are 504 new fits over two immediate variants, ordinary three-ball coverage and its unit-weight shared kernel. Together with the checked previous controls, the app displays 1,260 paired accuracy records. The first MLP comparison uses the strongest of MaxHerding, classifier-weighted full-pool U-Herding and both measured fixed PC settings. The second also includes the matched three-ball coverage parent. The published U-Herding supplement is specific to the 1NN comparison.

| Clean MLP | Three reference families | Including the coverage parent |
|---|---:|---:|
| CIFAR-100 BYOL | 13/14 +0.53 | 10/14 +0.15 |
| CIFAR-100 SimCLR | 12/14 +0.60 | 9/14 +0.40 |
| ImageNet50 BYOL | 1/14 −1.16 | 0/14 −1.20 |
| Barlow Twins | 4/14 −0.52 | 4/14 −0.55 |
| MoCo | 6/14 +0.01 | 5/14 −0.04 |
| All five | 36/70 −0.11 | 28/70 −0.25 |
| CIFAR-100N, all four encoders | 13/56 −0.74 | 11/56 −0.84 |

The positive three-bank result is specific to 1NN. Even there, refreshing immediately instead of once a batch changes the clean average by +0.076 points on BYOL, +0.010 on SimCLR and −0.226 on ImageNet50. Much of the gain comes from the kernel and the discount together. Refresh timing by itself does not support a large improvement.

## Alternative and failed checks

* A single historical radius with immediate discount gets 14/14 +0.85 on SimCLR, 14/14 +0.87 Barlow Twins, 13/14 +0.66 ImageNet50, 11/14 +0.36 BYOL and 9/14 +0.19 MoCo against the matched envelope. On the separate validation split the means on BYOL and MoCo turn nonpositive. Keep one rule across all banks.
* A single radius from the earlier ordinary PC validation sweep reduces BYOL to 5/14. Moving ImageNet50 to the best fixed PC test radius reduces it to 9/14. See [the protocol](IMMEDIATE_RADII.md).
* In the three-radius batch rule, the original reciprocal discount achieved +0.44 over five banks. Half power, double power and the close-match rule gave +0.33, +0.15 and +0.17. Using all seven radii gave +0.31. See [the weight study](DISCOUNT_SWEEP.md).
* Equal graph volume failed on ImageNet50. The nearest-13 ball failed on BYOL. The graph-agreement surrogate favored the upper radius boundary on all four CIFAR banks. Confidence and distance corrections did little. See [pool-only](POOL_RADIUS.md) and [confidence](RADIUS_CONFIDENCE.md) protocols.
* Across all five banks the immediate three-radius rule wins 56/70 +0.46 points against the three families, 54/70 +0.41 using the matching coverage control and 43/70 +0.08 against the larger envelope. The latter also includes NPC, the six [Fermat graph settings](FERMAT.md), published U, calibrated PC and TypiClust where available.
* Against the requested three families on the original synthetic draws the three-radius rule gets **141/280 −0.13** on symmetric 20–50% and **146/280 −0.02** on asymmetric 20–50%. The fixed human CIFAR-100N condition is **39/56 +0.28**. Results share nested budgets and images. There is no general noisy-data win.

## Independent changes in the pool and annotations

Rebuilt both rules on five 80% training subsets per encoder. None of the graph or selections was reused from the full pool. Against the higher score of both fixed PC radii at each budget, plus ordinary three-ball coverage for the three-ball rule, mean gain was positive in **25/25** subsets for the three-radius immediate rule and 23/25 for single-radius immediate. The three-radius mean gains were +0.51 BYOL, +0.59 SimCLR, +0.91 ImageNet50, +0.32 Barlow Twins and +0.20 MoCo. Each uses the same test images. Random subsets overlap. These are coverage comparisons, with no U-Herding or MaxHerding refit on the subsets.

[Exact 1NN expectation and 200 paired draws](EXPECTED_NOISE.md) address the high variance from synthetic labels. Two different questions matter. If each strategy is scored by its expected accuracy, the best fixed reference is the one with the highest mean at that budget. If we let the reference switch on each draw, the candidate must beat *every* control on that draw. The latter is harder. Only MaxHerding and the fixed PC controls have label-independent selections here.

| Symmetric 20–50%, 100–1,400 | Exact vs. best fixed mean | Draws beating all fixed controls | Mean vs. per-draw maximum |
|---|---:|---:|---:|
| BYOL | 48/56 +0.37 | 52.0% | −0.02 |
| SimCLR | 52/56 +0.45 | 61.1% | +0.27 |
| ImageNet50 | 52/56 +0.36 | 37.9% | −0.66 |
| Barlow Twins | 32/56 +0.17 | 47.7% | −0.05 |
| MoCo | 40/56 +0.15 | 40.7% | −0.28 |

The old ImageNet50 PC history stored 1,400 selections. For the extended replay the 0.65 graph was rebuilt, all 1,400 IDs matched and all 20 budgets reproduced the original membership hashes and accuracy under each observed annotation vector. The later long-budget cache uses a different radius. The stronger 0.825 and 0.850 curves remain in the comparison.

[Relative occupancy](DIRECTION_DENSITY.md) replaces the unit scale in the denominator by the expected overlap with a random set of C images. With three radii this lifted ImageNet50 from +0.50 to +0.86 against the matched controls but reduced BYOL from +0.53 to −0.71. Keep the original immediate weight as the cross-bank candidate.

## Relation to prior work

The greedy coverage objective comes from [ProbCover](https://arxiv.org/abs/2205.11320) and [MaxHerding](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/11051_ECCV_2024_paper.php). [Uncertainty Herding](https://arxiv.org/abs/2412.20644) provides the weighted coverage perspective. Other ways to change coverage include [Fermat ProbCover](https://arxiv.org/abs/2611.13448) using path distances and [graph coverage with heat diffusion](https://arxiv.org/abs/2606.22002). [Leverage in active learning](https://proceedings.iclr.cc/paper_files/paper/2024/file/7f05193e5487287a890df7fbc3554427-Paper-Conference.pdf) predates this study. The idea under investigation is the immediate reciprocal directional count on the graph-shared ball kernel. These comparisons do not establish priority or superiority over all relevant methods.

## Reproduction

Use the same pinned input caches described in the [original study](DIRECTION_RESULTS.md). Run from this directory. Bank arguments are byol, simclr, barlow, moco and imagenet50. The selection archives use local eligible indices. The metadata records feature-bank, full-label-vector and selected-set checks. No image features or individual labels are included in this commit.

1. Run pool_radius.py for all banks then lock, followed by pool_radius_score.py for all banks then report. Run radius_confidence.py on every bank and radius_mixture.py for every bank then lock. Use radius_mix_score.py for the scores then report.
2. Run discount_sweep.py on all banks then lock, followed by discount_score.py on all banks then report. Run immediate.py on all banks then lock, then immediate_score.py on all banks then report.
3. Run immediate_references.py and immediate_interval.py. Use immediate_validation.py, immediate_pool.py and immediate_noise.py with every bank followed by report.
4. Repeat selection, lock, evaluation and report with immediate_radii.py plus immediate_radii_score.py, then direction_density.py plus direction_density_score.py.
5. Run immediate_cpu.py for every bank followed by report. It reuses the pinned lab training code with one thread per process.
6. Run test_pool_radius.py and test_immediate_noise.py. The app test is test_training_radius_panel.py under the dashboard directory.
