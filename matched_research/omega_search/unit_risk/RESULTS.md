# Risk-only coverage

Changing only the weight from 1+u to u made symmetric noise the strongest domain. At 400, 800, 1200, 1600 and 2000 labels, over the three 5,000-image pool draws, the new weight gained 1.04 points against unit-weight MaxHerding. The extra gain due to removing the offset was 0.36 points. Synthetic noise realizations were fixed, and the held-out clean CIFAR-100 test set supplied all evaluation targets. Nested checkpoints and overlapping pools make these win counts descriptive.

| Labels supplied | vs MaxHerding (pp) | Wins | vs 1+u bootstrap (pp) | Wins |
|---|---:|---:|---:|---:|
| Clean | −0.70 | 2/15 | −0.24 | 3/15 |
| Symmetric 20% | +1.27 | 15/15 | +0.42 | 14/15 |
| Symmetric 30% | +1.10 | 15/15 | +0.40 | 10/15 |
| Symmetric 50% | +0.75 | 14/15 | +0.26 | 11/15 |
| Asymmetric 20% | +0.32 | 13/15 | −0.11 | 6/15 |
| Asymmetric 30% | +0.40 | 12/15 | +0.01 | 6/15 |
| Asymmetric 50% | −0.13 | 5/15 | +0.24 | 7/15 |
| CIFAR-100N human | +0.52 | 11/15 | +0.18 | 9/15 |

Across symmetric rates, the 1+u control comparison won 35/45. Its per-pool mean gains were +0.49, +0.50 and +0.08 points. No domain passed both the +1.00 and +0.50 initial promotion thresholds. The paired raw results and score.py contain all budgets and permit reproducing the table.
