# Two fresh symmetric-noise draws with the original NPC acquisitions

Both fresh draws completed all 448 native fits (two acquisitions, two encoders, four symmetric rates and fourteen budgets per draw). Each acquisition starts from zero and fits the released NPC/AUM training loop on its own observed labels. Every compared readout sees the exact AUM-kept labels for its acquisition. Clean and the official fixed CIFAR-100N evaluation are reported separately in the [original grid](../prototype_transfer_20261211/RESULTS.md).

Each entry gives strict wins out of the 56 budget–noise settings and the mean accuracy gain in percentage points. The last column takes the weaker of ordinary and Weighted NPC with the local classifier at each budget, minus the best original NPC classifier or SimpleShot from either acquisition. See [per-rate results](summary.csv) and [paired budgets](paired.csv).

| Bank | Draw | Local vs original NPC | Local vs matched global covariance | Both local classifiers vs strongest NPC/SimpleShot |
|---|---|---:|---:|---:|
| CIFAR-100 BYOL | 2026121201 | 56/56, +7.80 | 50/56, +0.84 | 53/56, +2.69 |
| CIFAR-100 BYOL | 2026121202 | 56/56, +7.04 | 49/56, +0.79 | 55/56, +3.10 |
| CIFAR-100 SimCLR | 2026121201 | 56/56, +4.61 | 14/56, −0.25 | 55/56, +2.15 |
| CIFAR-100 SimCLR | 2026121202 | 56/56, +4.40 | 21/56, −0.10 | 54/56, +2.14 |

For all four noise rates on both encoders, the two local classifiers jointly meet the preregistered +0.50 pp / 12-of-14 threshold on both draws against the NPC/SimpleShot reference set. Against global covariance, the local component independently passes 30%, 40% and 50% on BYOL and no rate on SimCLR. The same official test images and classifier seed were used throughout.
