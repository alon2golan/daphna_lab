# ImageNet50 density voting on two fresh noise draws

The original low-budget advantage failed to reproduce on both independent annotation draws. All 48 classifier evaluations finished. Each comparison uses the same 2,500 clean test images, training seed zero, and budgets 100, 200, 300, and 400. Gaps are accuracy percentage points against the better of MaxHerding and plain ProbCover at each budget. MaxHerding was stronger in all 16 comparisons.

| Noise draw | Symmetric noise | Native MLP mean gap | Budget wins | 1NN mean gap | Density minus Max, fraction of purchases with wrong labels |
|---|---:|---:|---:|---:|---:|
| 2026121101 | 20% | −1.18 | 1/4 | −2.15 | +1.85 pp |
| 2026121101 | 30% | −2.51 | 1/4 | −2.63 | +2.23 pp |
| 2026121102 | 20% | +1.69 | 3/4 | +2.05 | −3.06 pp |
| 2026121102 | 30% | +3.10 | 3/4 | +3.47 | −5.29 pp |

Density voting beat plain ProbCover at all 16 budgets. Its advantage over MaxHerding changed sign with the annotation draw. The corruption column is descriptive and averages the four budget-specific percentages. The original rule required at least three budget wins and a mean gain of 0.50 pp in each of the four rows. Two rows passed. Adding classifier U-Herding to the pointwise strongest reference can only lower each gap, so the registered rule closed the experiment at stage one.

`accuracy_stage1.csv` records every native MLP accuracy, 1NN accuracy, purchased corruption count, annotation digest, and training-membership digest. `paired_stage1.csv` shows the absolute accuracies and gaps at each budget. `summary_stage1.csv` and `decision_stage1.json` give the registered decision. `manifest.json` and `jobs.csv` record the fixed input hashes, noise seeds, and completed Slurm jobs. To reproduce on the lab cluster, use `bash submit.sh 1` from the project directory `/cs/labs/daphna/tomn/projects/imagenet50_density_confirmation_20261211`.
