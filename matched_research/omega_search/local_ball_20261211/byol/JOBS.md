# CIFAR-100 BYOL jobs, 2026-12-11

All three campaigns live under `/cs/labs/daphna/tomn/projects/`. Each grid covers seed 0, budgets 100 through 1,400 by 100, clean labels, symmetric and asymmetric noise at 20/30/40/50%, and the fixed official CIFAR-100N annotations. All use the archived native MLP and clean-test 1NN evaluators.

| Directory | Method | Prerequisite | Selection | Fit | Verified CSV export |
|---|---|---:|---:|---:|---:|
| `covherding_local_ball_20261211/byol` | Local ball | — | 32906166 | 32906167 | 32906168 |
| `covherding_density_vote_20261211/byol` | Density vote | — | 32906457 | 32906466 | 32906500 |
| `covherding_uncertainty_curve_20261211/byol` | Exponential and logarithmic bootstrap uncertainty | 32906582 | 32906583 | 32906584 | 32906585 |

Each directory stores its own `accuracy.csv`. Curvature compares against the archived `radius_outer_bootstrap` order from `cifar100_covsplit_20261208/byol`. Its prerequisite replays linear uncertainty on clean labels and compares the first 200 local indices, global training rows and observed labels exactly. Its audit evidence is `linear_replay.json`.
