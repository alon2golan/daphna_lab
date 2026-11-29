# Local correction gain

The native coverage experiment on three 5,000-image pools completed 1,920 test evaluations. Each method acquired between 100 and 2,000 stored observations in batches of 100. All arms had the same initial 100 rows per pool. Scores from all 480 development control checkpoints matched the independent reference pilot exactly. All accuracies use cosine 1NN on the 10,000 original clean test labels.

Mean paired differences in test accuracy, in percentage points. Win counts compare the new gain weight to the named control at 400, 800, 1200, 1600 and 2000 labels on each of the three pools.

| Annotation condition | vs MaxHerding | Wins | vs bootstrap | Wins |
|---|---:|---:|---:|---:|
| Clean | −0.27 | 4/15 | +0.20 | 11/15 |
| Symmetric 20% | +0.99 | 15/15 | +0.14 | 10/15 |
| Symmetric 30% | +1.10 | 15/15 | +0.40 | 10/15 |
| Symmetric 50% | +0.34 | 13/15 | −0.15 | 5/15 |
| Asymmetric 20% | +0.58 | 14/15 | +0.15 | 13/15 |
| Asymmetric 30% | +0.57 | 13/15 | +0.18 | 10/15 |
| Asymmetric 50% | −0.47 | 5/15 | −0.10 | 7/15 |
| CIFAR-100N human | +0.52 | 13/15 | +0.19 | 11/15 |

The strongest prespecified domain was symmetric noise, averaging +0.81 pp over MaxHerding at 43/45 cells. The extra term beyond bootstrap added +0.13 pp across that domain. Its paired differences on the two held-out pool draws were +0.23 and −0.13 pp versus bootstrap. The method missed the promotion criteria in all prespecified domains. No full-pool GPU run was launched for this arm. The pools can overlap and share noise, test images and nested budgets, so win counts are descriptive.
