# Kernel residual variance

Each row reports the mean paired change in clean test accuracy, in percentage points, at 400, 800, 1200, 1600 and 2000 labels over three independent 5,000-row pool draws. Both controls share the full coverage kernel, native greedy selector, 100-label batches, first 100 acquisitions and 1NN evaluator. The proposed weight measures the residual of all acquired anchors in the RBF kernel space. The nearest-anchor weight measures the residual of the nearest anchor alone.

| Training labels | vs MaxHerding | Wins | vs nearest-anchor weight | Wins |
|---|---:|---:|---:|---:|
| Clean | +0.29 | 12/15 | +0.42 | 11/15 |
| Symmetric 20% | +0.64 | 13/15 | +0.47 | 13/15 |
| Symmetric 30% | +0.78 | 13/15 | +0.46 | 14/15 |
| Symmetric 50% | +0.14 | 7/15 | +0.09 | 9/15 |
| Asymmetric 20% | −0.19 | 5/15 | +0.29 | 12/15 |
| Asymmetric 30% | +0.14 | 10/15 | +0.34 | 10/15 |
| Asymmetric 50% | −0.01 | 7/15 | +0.17 | 10/15 |
| CIFAR-100N human | +0.20 | 10/15 | +0.56 | 11/15 |

Symmetric settings averaged +0.52 pp vs MaxHerding and asymmetric settings averaged −0.02 pp. No prespecified domain crossed the 1 pp replication threshold. All native MaxHerding rows reproduced their archived acquisition-order digest and accuracy. The exact Cholesky updates completed without regularization, and a small direct-solve check verified the block residual to absolute tolerance 1e−12. All 1,440 evaluations are included. Win counts are descriptive because checkpoints are nested and use the same test set.
