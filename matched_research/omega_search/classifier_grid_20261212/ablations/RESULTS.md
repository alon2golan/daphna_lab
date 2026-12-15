# Local and Global Neighbours ablations

[Open the live page](http://127.0.0.1:18510/neighbour-ablations) · [Study design](PROTOCOL.md) · [Bank-level results](summary.csv) · [Pseudocode](../../../../vast_herding_dashboard_20261120/neighbour_ablations.md)

## Recommendation

Keep the original 13-neighbour residuals, feature centering, unit vectors, class means and cosine prediction. Replace the linear map before normalization. Let $D$ be the covariance of the residuals, $p$ the dimension, and $\tau=\operatorname{tr}(D)/p$.

- Original Local uses $D^{-1/4}$.
- For consistency use $(D+3\tau I)^{-1}$. This is the normalized result of shrinkage $\lambda=0.75$ and exponent $\alpha=1$.
- For a higher mean use $(D+\tau I)^{-3/4}$. This corresponds to $\lambda=0.5$ and $\alpha=0.75$.

Each change leaves the labeled set fixed. The identity term limits amplification of near-zero variance directions. The scalar multiplier in the usual shrinkage formula disappears during vector normalization.

## Main results

These are clean test accuracies in percent averaged over 100–1,400 labels. Gain in percentage points and strict wins are relative to original Local. Random is the average of ten shuffles within a cell. Random, MaxHerding and ProbCover have equal weight. A cell is one feature bank, selection method, noise rate and budget. All values use paired inputs.

| Variant | Clean, 126 cells | Symmetric 20–50%, 504 cells | Human CIFAR-100N, 84 cells |
|---|---:|---:|---:|
| Original Local | 61.413 | 54.665 | 44.762 |
| Original Global | 60.520 (−0.892, 46) | 52.430 (−2.235, 90) | 43.880 (−0.882, 22) |
| Local λ=0.75, α=1 | 62.043 (+0.630, 125) | 55.390 (+0.725, 503) | 45.170 (+0.408, 84) |
| Local λ=0.5, α=0.75 | 62.118 (+0.705, 117) | 55.463 (+0.798, 492) | 45.225 (+0.462, 84) |
| Local λ=0.5, α=1 | 62.121 (+0.708, 111) | 55.452 (+0.787, 447) | 45.210 (+0.447, 80) |
| Local k=100, λ=0, α=0.5 | 61.841 (+0.428, 85) | 55.489 (+0.824, 401) | 45.142 (+0.380, 69) |

**Clean.** The leading two means differ by 0.003 pp. The consistent inverse is first on clean BYOL validation across all 310 settings and first on BYOL test. On clean SimCLR the strongest setting is Global with λ=0.75, α=0.75 (+0.596). ImageNet50 favors Local λ=0.5, α=1 (+1.539). The consistent inverse beats original Global by just 0.018 pp on clean SimCLR.

**Symmetric noise.** The 100-neighbour version has the highest mean, driven by 40% and 50% noise (+0.925 and +1.111). Its gains at 20% and 30% are +0.558 and +0.700. Local λ=0.5, α=0.75 scores +0.721, +0.767, +0.847 and +0.857 in order. The consistent inverse scores +0.676, +0.704, +0.766 and +0.752. At 1,500–2,000 labels the 100-neighbour version gains only +0.154 on symmetric noise and loses 0.057 on clean data.

**Human noise.** Local λ=0.5, α=0.75 wins all 84 pairs, with +0.543 on BYOL and +0.382 on SimCLR. Training uses the pinned official human vector verified against the clean order before indexing. No human labels apply to ImageNet50.

### Transfer of the consistent inverse

| Bank or acquisition | Clean gain | Symmetric gain | Human gain |
|---|---:|---:|---:|
| CIFAR-100 BYOL | +0.458 | +0.539 | +0.483 |
| CIFAR-100 SimCLR | +0.340 | +0.368 | +0.334 |
| ImageNet50 BYOL | +1.092 | +1.266 | — |
| Random | +0.686 | +0.753 | +0.500 |
| MaxHerding | +0.721 | +0.822 | +0.395 |
| ProbCover | +0.482 | +0.599 | +0.329 |

Including 1,500–2,000, the consistent inverse wins 179 of 180 clean cells, 719 of 720 symmetric cells and all 120 human cells. Both remaining cells are ties. These are within-benchmark comparisons. Successive budgets overlap and the CIFAR feature banks share images.

### What matters

Each diagnostic uses original Local as the reference. This isolates the effects of the changes before combining them.

| Change | Clean gain | Symmetric gain |
|---|---:|---:|
| Move 75% toward average variance, original exponent | −0.817 | −0.978 |
| Invert without shrinkage | −1.838 | −2.414 |
| Both changes together | +0.630 | +0.725 |
| Move 50% toward average variance, original exponent | −0.400 | −0.482 |
| Exponent 0.75 without shrinkage | −0.136 | −0.215 |
| Both changes together | +0.705 | +0.798 |
| Replace nearest neighbours with random peers | −0.900 | −2.240 |
| Use individual pair differences | +0.169 | +0.097 |
| Keep only diagonal variances | −1.364 | −1.539 |
| Remove feature centering | −1.691 | −1.279 |
| Remove final feature normalization | +0.058 | +0.020 |
| Remove class mean normalization | −1.440 | −3.246 |
| Two prototypes per class | −2.012 | −5.600 |
| Untransformed 1NN | −6.732 | −18.107 |
| Local transform with 1NN | −3.497 | −16.052 |
| Fit geometry on labeled images alone | −3.705 | −5.027 |
| All labeled images and 10% of unlabeled images | +0.132 | +0.334 |

The 10% pool result is positive on all three banks with the original transform. Each acquisition uses one pool ordering. Combining a reduced pool with shrinkage was outside this grid. The pool gains should not be added to the transform gains.

## Validation and replication

The choices frozen in [lock.json](lock.json) used only CIFAR-100 BYOL validation on the original k and exponent grid. The chosen Local settings transfer with +0.086 clean (100, 0.25) and +0.378 symmetric (200, 0.3). The Global choices give −0.786 clean (0.15) and −1.529 symmetric (0.1) against original Local. Validation uses extra held-out clean labels. All broader shortlist and per-bank findings are exploratory. ProbCover radii came from a prior clean test sweep. There is no independent SOTA evaluation here.

Two additional symmetric training-label draws and random selections 10–19 and 20–29 checked 24 configurations. They share the original test images. Across the two draws at 100–1,400, the consistent inverse wins 1,002 of 1,008 cells with one tie and five losses (+0.674). Local λ=0.5, α=0.75 wins 978 (+0.742). Local k=100, α=0.5 wins 877 (+0.800). Count each repeat separately for these totals. The app's combined view averages draws before counting wins. MaxHerding and ProbCover use identical clean and human histories across repeats.

## Reproducing the study

The archived correct counts in results/ are sufficient to rebuild the app dataset with NumPy and pandas. Run the following in this directory.

```sh
python3 lock.py
python3 export.py
python3 ../../../../vast_herding_dashboard_20261120/test_neighbour_ablations.py
```

For a fresh run with the lab feature cache, run prepare.py and repeat_inputs.py locally. Stage the scripts, JSON manifests and three generated input NPZ files in a fresh Phoenix directory. The cluster commands are below. Each array index handles one bank and one task. The last array includes the main Global grid and both additional draws.

```sh
bash submit.sh sweep 0-44
bash submit.sh alternatives 0-23
bash submit.sh pool 0-35
bash submit.sh repeat 0-8
```

Collect results/ before exporting. The archived run used arrays 32968314, 32968362, 32968384 and 32968436. There are 114 outputs, 310 main variants and 4,080 main checkpoints per variant before averaging shuffles. runtime.csv records elapsed time inside each worker. No features, images or annotation vectors are distributed here.

Membership and label hashes agree with all 680 matched MaxHerding and ProbCover records from the prior page. Recomputed Local and Global each differ by one prediction count on one of those records, a difference of 0.01 pp. All 680 centered-cosine scores match. All gains use recomputed controls. A separate NumPy replay in replay.py matched the exact correct counts on 30 sampled checkpoints of the two recommended variants.
