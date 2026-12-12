# Centering the observed class indicators

Subtracting $T/100$ from each observed class sum before normalizing produced a mean change of **+0.038 pp** under symmetric noise and **+0.008 pp** under asymmetric noise. No condition passed the prespecified criterion. The centered-label direction stops here.

| Labels on CIFAR-100 SimCLR | Centered vs original local prototype, all 14 budgets | Paired test-image 95% interval, pp | Centered vs strongest complete control, four budgets |
|---|---:|---:|---:|
| Clean | 12/14, +0.037 | −0.001 to +0.076 | 0/4, −0.99 |
| Symmetric 20–50% | 36/56, +0.038 | +0.013 to +0.063 | 0/16, −0.66 |
| Asymmetric 20–50% | 29/56, +0.008 | −0.020 to +0.035 | 0/16, −1.22 |
| CIFAR-100N | 7/14, −0.021 | −0.071 to +0.029 | 1/4, −0.68 |

The parent produced identical scores to all 140 archived fresh checkpoints before comparison. The complete control takes the best of original local and global prototypes, SimpleShot, raw 1NN, frozen graph diffusion, and the original MaxHerding, full-pool U-Herding and fixed ProbCover MLPs at each budget. The test-image intervals condition on one fixed annotation draw and preserve within-image correlations across rates and budgets.

[Paired results](paired.csv) · [Exact mechanism and frozen decision](PROTOCOL.md) · [All rates](summary.csv)
