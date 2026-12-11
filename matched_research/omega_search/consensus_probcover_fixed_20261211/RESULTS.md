# Fixed 0.65 ProbCover consensus results

All 1,400 raw published selections replayed exactly on BYOL and SimCLR. Each cell below gives the 14-budget mean 1NN accuracy gain in points and strict wins against the strongest of raw fixed ProbCover, eligible-calibrated ProbCover, MaxHerding, and full-pool U-Herding at each budget. The same train pool, official human-label order, and clean 10,000-image CIFAR-100 test set were shared by the two arms.

| Condition | BYOL | SimCLR |
|---|---:|---:|
| Clean | −2.87 (0/14) | −1.42 (2/14) |
| Symmetric 20% | −3.49 (1/14) | −1.90 (0/14) |
| Symmetric 30% | −3.52 (1/14) | −1.33 (2/14) |
| Symmetric 40% | −4.29 (1/14) | −1.06 (1/14) |
| Symmetric 50% | −2.62 (1/14) | −1.86 (0/14) |
| CIFAR-100N human | −2.71 (1/14) | −1.56 (0/14) |

Against its direct raw 0.65 ProbCover reference, the candidate lost 2.87 pp on clean BYOL and 1.42 pp on clean SimCLR. Against NPC and weighted NPC on clean BYOL, the gaps were −2.84 and −2.96 pp. On clean SimCLR they were −0.91 and −1.15 pp. Each comparison uses the identical raw 1NN readout. No condition met the native promotion rule.

Smoothing increased the number of qualifying edges from 870,672 to 1,641,562 on BYOL and from 502,122 to 1,170,906 on SimCLR. Under the same radius, this change altered both the eligible representatives and their counts. `paired.csv` records all 1,344 contrasts across 168 evaluation cells, `summary.csv` gives 96 aggregated contrasts, and each bank folder contains the raw accuracy grid, order replay certificate, and gate. Slurm IDs are in `jobs.csv`.
