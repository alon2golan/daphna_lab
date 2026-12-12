# Five classifiers on fixed Barlow Twins and MoCo-v2+ acquisitions

Every classifier receives the same ordered images and observed labels for each acquisition, budget, noise vector and seed. The local and global classifiers also use all 45,000 eligible **unlabeled** features to estimate their geometry. Their gains describe classification with access to those pool features. This experiment holds acquisition fixed.

All five classifiers completed all 1,600 checkpoints, including 400 native MLP evaluations for the two calibrated selectors. Each native 1NN percentage agrees with its independent cosine replay.

## Primary comparison

These rows pool MaxHerding, full-pool classifier U-Herding and ProbCover at the original radius 0.65 on both feature banks. They use 100 through 1,400 labels in steps of 100. Each cell gives strict wins and mean test accuracy gain in percentage points for local prototypes. The nested budgets, methods and banks share examples, so the counts are descriptive. There is one seed per condition.

| Observed labels | Local vs global | Local vs MLP | Local vs 5NN | Local vs 1NN |
|---|---:|---:|---:|---:|
| Clean | 34/84, +0.08 | 84/84, +5.07 | 84/84, +6.42 | 84/84, +6.58 |
| Symmetric 20–50% | 287/336, +0.95 | 336/336, +9.32 | 336/336, +8.51 | 336/336, +15.93 |
| Asymmetric 20–50% | 276/336, +0.53 | 318/336, +6.18 | 331/336, +6.12 | 332/336, +8.19 |
| CIFAR-100N | 71/84, +0.60 | 84/84, +8.52 | 84/84, +7.62 | 84/84, +11.56 |

The local covariance has a clearer advantage over global covariance under symmetric noise. On clean Barlow Twins each original acquisition favors global by 0.04–0.09 pp on average. [All 100–2,000 scores](accuracy.csv) and [measured counts](coverage.csv) also include the separately calibrated ProbCover histories.

On those calibrated histories, symmetric 20–50% noise and 100–1,400 labels, local beat global 49/56 on Barlow (+1.08 pp) and 54/56 on MoCo (+1.06 pp). It beat the native MLP at all 56 checkpoints on each bank (+8.11 and +8.93 pp respectively).

## Checks

- The archived feature sources are `cifar100_covsplit_20261208/{barlow,moco}` on Phoenix. The original training bank’s entire 50,000-row clean vector must equal the CIFAR-100N clean release before applying eligible indices. The fixed human vector must match SHA-256 `fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319`. Test accuracy uses the 10,000 original clean test labels. All banks share one original annotation vector per condition.
- The historical MLP used 300 epochs and seed 0. Each of the 1,200 primary entries joins [the original exports](../../adaptive_coverage/split_20261208/exports) by method, condition, budget, seed, annotation hash and ordered image-and-label hash. The raw-feature 1NN replay matched all 1,200 archived percentages exactly.
- The 5NN readout uses normalized raw features, unweighted votes and the nearest voter among tied classes. Exact similarity ties preserve acquisition order. For nearest labels 7, 4, 1, 4, 7, it predicts 7. The earlier LC5 acquisition score uses only the highest vote count. It never decided this classification tie.
- The prototype transforms and cosine predictor come directly from the hash-pinned implementations in `prototype_transfer_20261211`. Local uses residuals from the 13 nearest eligible images. Global uses the normalized features. [Barlow audit](barlow/readout_audit.json) and [MoCo audit](moco/readout_audit.json) give hashes.
- Calibrated ProbCover uses the largest radius at which 95% of training neighborhoods are pure under 100 unlabeled k-means clusters. [Barlow](barlow/calibration.json) uses 0.55 (96.42%), reproducing all 1,400 previously saved selections before extending to 2,000. [MoCo](moco/calibration.json) uses 0.50 (96.26%), obtained by replaying the same calibration code. The next radii fell to 92.50% and 92.55% respectively. Neither calibrated graph uses test labels.

## Reproduction

The matching Phoenix path is `/cs/labs/daphna/tomn/projects/classifier_grid_20261212/extra`. The guarded scripts `submit.sh`, `purity.sh` and `submit_native.sh` respectively evaluate the primary orders, calibrate each bank and evaluate its extra order, and fit the native classifier once calibration is ready. Run `bash sync.sh && python3 report.py` locally in this directory to collect measured results. The native arrays are 32915884 for Barlow and 32915899 for MoCo.
