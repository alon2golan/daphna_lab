# Inverse-dimension target voting

The geometry-only weight improves some parent methods. No clean arm clears the three-reference comparison on either classifier. Both tables show strict wins and mean test-accuracy gain in percentage points. At each budget the three references are MaxHerding, classifier U-Herding and ProbCover. The eight-control comparison adds released U-Herding, calibrated ProbCover, TypiClust and the two original NPC variants.

## Primary evaluation with the original MLP

All 24 clean MLP checkpoints finished at 100, 400, 800 and 1,400 labels. The SimCLR MaxHerding improvement comes almost entirely from the first 100. Its gains over its parent are +2.71, +0.12, −0.03 and +0.11 pp. Against the strongest three, only the first budget wins (+0.66 pp).

| Clean labels | New target vote in | vs own parent | vs strongest of three | vs strongest of eight |
|---|---|---:|---:|---:|
| CIFAR-100 SimCLR | MaxHerding | 3/4, +0.73 | 1/4, −0.06 | 1/4, −0.17 |
| CIFAR-100 BYOL | MaxHerding | 3/4, +0.34 | 0/4, −2.57 | 0/4, −2.57 |
| ImageNet50 BYOL | MaxHerding | 1/4, −0.45 | 0/4, −1.37 | 0/4, −2.06 |
| CIFAR-100 SimCLR | ProbCover | 1/4, −0.34 | 1/4, −0.34 | 1/4, −0.45 |
| CIFAR-100 BYOL | ProbCover | 2/4, −0.93 | 2/4, −0.93 | 2/4, −0.93 |
| ImageNet50 BYOL | ProbCover | 3/4, +0.56 | 0/4, −10.01 | 0/4, −10.70 |

On the official fixed human CIFAR-100N annotations, weighted MaxHerding won 4/4 (+0.95 pp) vs MaxHerding on BYOL and 2/4 (+0.83 pp) on SimCLR. Against the strongest three these became 1/4 (−0.74 pp) and 2/4 (−0.045 pp). Weighted ProbCover lost to the strongest three at all eight human-label checkpoints.

All 232 original 300-epoch classifier checkpoints and 60 additional fits finished. The [four-budget checks](conditions.csv) cover 58 arm, bank and annotation combinations. The [frozen criteria](PROTOCOL.md) concern each condition separately. The [paired scores](paired.csv) and [regime summaries](summary.csv) keep 1NN and the MLP separate.

For each of the six follow-ups, the table includes the original four budgets and ten additional budgets on the same labeled history. Each entry gives strict wins and the mean difference in accuracy in percentage points. Only weighted ProbCover on SimCLR under 40% asymmetric noise reached 12 wins and a half point against the three main references. This gain weakened against the eight and did not transfer to BYOL.

| Data | Parent selector | vs strongest of three | vs strongest of eight |
|---|---|---:|---:|
| CIFAR-100 SimCLR, asymmetric 40% | ProbCover | 12/14, +0.84 | 10/14, +0.41 |
| CIFAR-100 BYOL, asymmetric 40% | ProbCover | 6/14, +0.05 | 4/14, −0.31 |
| CIFAR-100 SimCLR, asymmetric 40% | MaxHerding | 10/14, +0.47 | 7/14, +0.04 |
| CIFAR-100N SimCLR, human | ProbCover | 2/14, −1.19 | 0/14, −1.71 |
| CIFAR-100N BYOL, human | ProbCover | 1/14, −1.11 | 1/14, −2.03 |
| CIFAR-100N SimCLR, human | MaxHerding | 8/14, +0.24 | 5/14, −0.28 |

## Secondary evaluation with cosine 1NN

All six unit-weight replays match the original 1,400 choices in order. The six new orders generated 812 paired checkpoints over 14 budgets.

| Clean labels | New target vote in | vs own parent | vs strongest of three | vs strongest of eight |
|---|---|---:|---:|---:|
| CIFAR-100 SimCLR | MaxHerding | 14/14, +1.15 | 5/14, −0.10 | 2/14, −0.21 |
| CIFAR-100 BYOL | MaxHerding | 13/14, +0.29 | 0/14, −4.74 | 0/14, −5.24 |
| ImageNet50 BYOL | MaxHerding | 3/14, −0.33 | 3/14, −0.33 | 2/14, −0.49 |
| CIFAR-100 SimCLR | ProbCover | 0/14, −0.41 | 0/14, −0.41 | 0/14, −0.53 |
| CIFAR-100 BYOL | ProbCover | 2/14, −0.43 | 2/14, −0.43 | 2/14, −0.93 |
| ImageNet50 BYOL | ProbCover | 12/14, +1.30 | 0/14, −4.63 | 0/14, −4.79 |

The largest improvement over MaxHerding was on SimCLR. With symmetric 20–50% noise it won 52/56 cells (+0.94 pp) over MaxHerding and 15/56 (−0.34 pp) over the strongest three. With asymmetric 20–50% the same comparisons were 55/56 (+1.57 pp) and 20/56 (−0.17 pp). On fixed human CIFAR-100N they were 10/14 (+1.03 pp) and 8/14 (+0.42 pp).

**What would repeat under fresh symmetric noise?** For fixed label-independent orders and 1NN, a clean correct prediction survives a uniform wrong-label rate η with probability 1−η. A wrong one becomes correct with probability η/(C−1). Thus E[Δη] = (1−ηC/(C−1)) Δclean for two fixed orders. On SimCLR the expected gain averaged over the four rates is +0.74 pp vs MaxHerding and −0.06 pp vs ProbCover. This identity applies to fixed pairs. It cannot predict the MLP, a label-dependent selector, or the strongest reference chosen after observing each noisy draw.

On clean SimCLR the paired 95% test-image interval for weighted MaxHerding is [+0.66, +1.63] pp vs MaxHerding and [−0.63, +0.44] vs ProbCover. For each test image, average the paired difference in correctness over the 14 budgets first. Compute the standard error of the equal-class average from within-class variances and report the mean ±1.96 SE. These descriptive intervals condition on the two fixed training orders, use one seed and omit training variation and selection among methods. [All intervals](paired_test_intervals.csv)

The weights altered class balance. At 1,400 labels the effective class count, 1/Σ p² from labeled class fractions, dropped from 93.2 to 84.6 on SimCLR MaxHerding. ImageNet50 ProbCover increased from 35.6 to 42.3, while ImageNet50 MaxHerding reached 49.2. These are post-selection summaries and played no role in choosing images. [Candidate counts](class_coverage.csv) · [Parent counts](../graph_variance_weight_20261211/class_coverage.csv)

## Reproduction

The Phoenix directory is `/cs/labs/daphna/tomn/projects/inverse_dimension_20261212`. Original jobs were 32915353–54 (SimCLR), 32915355–56 (BYOL), and 32915357–58 (ImageNet50). The odd jobs created both orders and checked the annotations. Each following even job trains the original classifier, with one active task per bank. Within each condition, the even index is ProbCover and the odd index is MaxHerding. Conditions start with clean, followed by CIFAR-100N on CIFAR only, symmetric 20/30/40/50%, then asymmetric 20/30/40/50%.

Run `bash sync.sh` locally to refresh the compact results. Run `python -B diagnose.py` in the remote study directory with the lab environment to recreate the paired class and test-image checks. The study needs only the existing frozen training and test banks, selectors and archived evaluation code.
