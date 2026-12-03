# Transferring the original rule to Barlow Twins

Both H(1+u) and all five reference selectors were rerun on the frozen Barlow Twins representation of the same images with the original radius and bandwidth. Every pair compared here uses Barlow Twins for both selection and prediction. The 45k acquisition rows, noisy annotation vectors, 5k validation rows and clean 10k test set match the BYOL experiment.

Across all 170 primary budgets with cosine 1NN, H(1+u) gained +1.41 points over MaxHerding (166 wins), +0.89 over lab U-Herding (158) and +0.71 over original 1+u (152). Joint wins were 146/170. The clean joint count was 17/17, the fixed-human count 16/17, and the symmetric-40 count 17/17. Plain ProbCover led overall by 0.34 points. Adding uncertainty to H alone gained 0.20 points. This is a test across pretrained image representations, using the same underlying CIFAR-100 examples. [All 1,200 nearest-neighbor checkpoints](one_nn.csv) · [Transfer protocol](PROTOCOL.md)

All 300 original-classifier transfer fits are complete. H(1+u) averaged 43.73% accuracy, with gains of +1.04 points over Max (41/50 wins), +0.60 over lab U (31/50) and +0.91 over 1+u (37/50). It won against all three at 28/50 checkpoints. The uncertainty multiplier added +0.03 points to H on this classifier, winning 25/50. Plain ProbCover averaged 43.63%, a 0.10-point difference.

| Five native budgets | vs Max | vs lab U | vs 1+u | vs plain ProbCover | Joint wins |
|---|---:|---:|---:|---:|---:|
| Clean | +0.85 | +0.21 | +0.89 | −0.24 | 2/5 |
| Symmetric 40% | +2.49 | +1.93 | +2.33 | +2.48 | 5/5 |
| Asymmetric 50% | +0.81 | +1.20 | +1.43 | +0.89 | 4/5 |
| CIFAR-100N human | +0.16 | +0.08 | 0.00 | +0.08 | 1/5 |

Only symmetric 40% and asymmetric 50% passed the individual gain and win thresholds over all three controls. The study missed the prespecified condition for extending to 17 neural budgets on this encoder. Two new draws and head seeds on BYOL also failed to reproduce the symmetric-40 advantage over lab U, illustrating sensitivity to the particular draw and fit. [All native measurements](accuracy.csv) · [Independent BYOL measurements](../uncertain_draw_confirmation/paired_summary.csv)
