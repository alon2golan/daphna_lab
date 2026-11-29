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

## Exploratory replication on two new pools and independent noise

Two new draws each supplied 5,000 candidate training images. Eight independent synthetic vectors per pool covered the four symmetric and four asymmetric noise rates. All three methods shared each draw. The generator exactly reproduced all six archived seed-0 noise vectors for the original rates before generating new ones. The native CIFAR-100 transition matrix directs each asymmetric flip to the next fine class in the same superclass. Noise seeds and vector digests accompany the raw CSVs.

| Labels supplied | vs MaxHerding (pp) | Wins | vs 1+u bootstrap (pp) | Wins |
|---|---:|---:|---:|---:|
| Clean | −0.37 | 2/10 | −0.12 | 3/10 |
| Symmetric 20% | +0.83 | 9/10 | +0.31 | 8/10 |
| Symmetric 30% | +0.64 | 10/10 | +0.35 | 8/10 |
| Symmetric 40% | +0.84 | 10/10 | +0.43 | 10/10 |
| Symmetric 50% | +0.53 | 8/10 | +0.33 | 6/10 |
| Asymmetric 20% | +0.65 | 9/10 | +0.04 | 5/10 |
| Asymmetric 30% | −0.18 | 2/10 | +0.09 | 5/10 |
| Asymmetric 40% | +0.44 | 7/10 | −0.02 | 4/10 |
| Asymmetric 50% | −0.37 | 2/10 | −0.32 | 2/10 |
| CIFAR-100N human | +0.13 | 6/10 | +0.08 | 6/10 |

The primary symmetric domain gained +0.71 pp vs MaxHerding (37/40) and +0.35 pp vs 1+u bootstrap (32/40). Symmetric gains were positive for both new pool/noise draws, with +0.94 and +0.48 pp vs MaxHerding, and +0.54 and +0.17 pp vs 1+u. The 1 pp target failed to replicate. The trial remains a reduced-pool 1NN result. Run score.py --replication for exact pairs by rate, domain and pool seed.
