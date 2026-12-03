# Uncovered support at 500, 600 and 700 labels

Plain uncovered support increased native classifier accuracy over MaxHerding by **0.70 percentage points**, winning 38 of 60 paired comparisons. The gain averaged +0.73 on the first 40,000-image pool and +0.67 on the second. Three of ten settings met the prespecified condition threshold on each pool separately: official CIFAR-100N, asymmetric 20%, and asymmetric 30%.

| Training labels | First pool vs MaxHerding | Second pool vs MaxHerding |
|---|---:|---:|
| Official CIFAR-100N | +0.62 (2/3) | +0.54 (2/3) |
| Asymmetric 20% | +1.08 (3/3) | +0.53 (2/3) |
| Asymmetric 30% | +1.06 (3/3) | +0.98 (3/3) |
| Clean | +1.72 (3/3) | +0.06 (1/3) |
| Symmetric 20% | +1.27 (3/3) | −0.18 (1/3) |
| Symmetric 30% | +0.48 (2/3) | −0.76 (0/3) |
| Symmetric 40% | +0.04 (1/3) | +1.12 (3/3) |
| Symmetric 50% | −0.70 (0/3) | +4.27 (3/3) |
| Asymmetric 40% | +2.30 (3/3) | −0.92 (0/3) |
| Asymmetric 50% | −0.58 (0/3) | +1.07 (3/3) |

The corresponding native gains averaged **+0.51 vs lab U-Herding** (38/60) and **+0.52 vs the original 1+u** (36/60). Uncovered support beat all three on the same budget 28/60 times. Across the two pools, zero settings passed against U-Herding and two passed against 1+u (clean and asymmetric 20%). On the secondary cosine 1NN readout the gains were +0.80 vs MaxHerding (50/60), +0.80 vs U-Herding (49/60) and +0.60 vs 1+u (45/60), with 39/60 simultaneous wins.

We selected these three previously unscored budgets after examining the 400 and 800 checkpoints. The 40,000-image pools share 35,576 training images, one test set, and the official human labels. Every row uses the same 300-epoch classifier, ordinary purchased labels, and paired feature and annotation inputs within its pool. All 240 streamed entries exactly matched the final native export. [Frozen protocol](PROTOCOL.md) · [Raw accuracy](accuracy.csv) · [Both-pool criteria](cross_pool.csv) · [All three comparisons](summary.csv)
