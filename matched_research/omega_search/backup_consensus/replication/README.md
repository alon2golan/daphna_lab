# Independent 5,000-image replication

Two new 5,000-image samples from the original 45,000-image acquisition pool use seeds 20261221 and 20261222. Within a seed, all four methods share the pool, original 100 purchases, annotation vector, fixed BYOL features, and 10,000 clean test examples. The pilot uses the pinned native dense MaxHerding selector. The two new weights, the original additive bootstrap weight, and unit MaxHerding each acquire their own later batches. All purchased labels enter the cosine 1NN readout. This replication tests the 1NN result on smaller pools at a higher sampling fraction.

We draw fresh symmetric and asymmetric annotations at 20%, 30%, 40%, and 50% independently by pool, noise family and rate. Human CIFAR-100N uses the shared official vector, verified against the full clean training bank before indexing; clean is separate. Per-seed JSON records the eight synthetic noise seeds, vector hashes and realized rates. Budget 100 is shared. The primary comparison covers 400 to 2,000 labels in steps of 100, with matched gains against both references. The pools share 531 of 5,000 images (10.62%). Successive budgets on a trajectory are dependent. They share the full 10,000-image test set.

Run `python run.py BANK ARCHIVE HUMAN SEED replicate_SEED.csv`, then `python score.py`. `BANK` contains the frozen full-bank arrays and their manifest, `ARCHIVE` the pinned source and ordered inputs, and `HUMAN` the aligned official CIFAR-100N files. Every experimental arm uses the same noise provider and native selector. None of these new pool or noise draws was used to choose weights.

## Results

All 1,600 1NN checkpoints finished. Each pooled comparison below covers 340 pairs (2 pool seeds × 10 annotation settings × 17 label budgets from 400 through 2,000). Gains are mean percentage points.

| Weight | Reference | Gain | Wins | Ties |
|---|---|---:|---:|---:|
| Both backups disagree | MaxHerding | +0.145 | 185 | 3 |
| Both backups disagree | Original 1+u | −0.060 | 156 | 3 |
| Backups agree on the alternative | MaxHerding | +0.331 | 245 | 2 |
| Backups agree on the alternative | Original 1+u | +0.126 | 180 | 2 |
| Backups agree on the alternative | Both backups disagree | +0.185 | 199 | 0 |

The consensus weight's mean gain over original 1+u was +0.095 on pool 1 and +0.156 on pool 2. Clean labels gave the clearest result, +1.177 over 1+u (34/34) and +0.499 over MaxHerding (31/34). Compared with original 1+u, the consensus weight gained +0.353 in asymmetric noise (86/136), lost 0.317 in symmetric noise (42/136 wins), and lost 0.061 on CIFAR-100N (18/34 wins). Absolute per-budget scores and paired gains are in `paired.csv`.
