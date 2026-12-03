# Does a fresh noisy annotation vector preserve the nearest-neighbor gain?

The two released-code arms buy the same images when their annotations change. H uses the count of uncovered neighbors. The matched unit uses one for each target. Each arm keeps its own verified purchase order from the authors' selector. Take the nearest purchase to each clean test image at all 17 budgets from 400 through 2,000. A new annotation draw changes the class predicted by that purchase. Use the same draw for both arms and every budget. The regular published margin arm depends on observed labels and requires a new selection for each draw.

For symmetric noise, let `e` be the fraction of the 50,000 training annotations flipped uniformly to one of the 99 other labels. A correct clean prediction stays correct with probability `1−e`. A wrong prediction becomes correct with probability `e/99`. Thus the expected H-minus-unit accuracy difference equals `(1−100e/99) × (clean difference)` at each budget. For asymmetric noise, apply each training class's original transition probabilities to the test images that inherit its label. The exact variance accounts for a purchase predicting many test images, the shared draw across both arms and budgets, and sampling symmetric flips without replacement.

Draw 4,096 fresh paired vectors per synthetic rate and estimate the fraction giving a mean gain of at least 0.5 percentage points with at least 14 strict wins in 17 budgets. The largest Monte Carlo standard error of that fraction is 0.78 percentage points. All 170 original differences must reproduce the independent stored cosine 1NN evaluator. Check the full human clean vector against the feature bank before subsetting and use the official fixed CIFAR-100N annotations as a separate condition. These results condition on one eligible pool and the original clean test set. The native classifier has its own trained-model evaluations.

The CPU replay uses the existing [draw and exact-moment calculation](../../../noise_expectation/README.md). Stage `released_draws.py`, `job.sh` and the updated `draw_wins.py` in the isolated cluster directory named in `job.sh`, then run `bash job.sh`.

| Noise rate | Symmetric, expected gain | Symmetric, fraction passing | Asymmetric, expected gain | Asymmetric, fraction passing |
|---|---:|---:|---:|---:|
| 20% | +2.78 pp | 99.6% | +2.74 pp | 99.5% |
| 30% | +2.43 pp | 97.1% | +2.37 pp | 97.2% |
| 40% | +2.08 pp | 91.9% | +2.00 pp | 91.4% |
| 50% | +1.73 pp | 85.8% | +1.63 pp | 83.7% |

Fixed clean 1NN gained 3.49 points and fixed human CIFAR-100N gained 2.89, averaging the 17 budgets. Both passed the two thresholds. Every original budget difference reproduced the archived evaluator, and all four symmetric expected gains matched the clean-gap formula to numerical precision. [Full draw statistics](draw_probabilities.csv) · [Every realized budget difference](draw_observed.csv)
