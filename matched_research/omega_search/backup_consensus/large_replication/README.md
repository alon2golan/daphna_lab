# Post-pilot clean-label 40k check

After the two fresh 5,000-image pools showed a gain from requiring both backups to support the same alternative on clean targets, we fixed that single acquisition rule and tested clean data on two existing 40,000-image pools. The paired CIFAR-100N human condition uses the official fixed annotation vector. We report both domains. The acquisition fraction is 1–5% at budgets 400–2,000, compared with 8–40% in the smaller replication.

We reuse the same eligible rows, first 100 purchases, fixed annotation vectors, feature bank, native kernel and batch selector as the original 40,000-image reference trajectories. The pools are the original seeds 20261207 and 20261208. They share 35,576 images, or 88.94%, and the test data and fixed human annotation vector are common to both. All 10,000 original clean test images enter evaluation at each checkpoint. Reference accuracies are from the archived unit-weight MaxHerding, additive 1+u and risk-only runs, evaluated with the same all-label cosine 1NN rule.

The runner verifies the original label and feature hashes, full clean-to-human training order, fixed test labels, eligible row checksums, first purchases and the ordered observed membership at all 240 reference checkpoints. It also checks the cache record from the previous dense/sparse validation. On each of the four new histories, all 100 purchases and gains at 400→500 are checked against the original dense selector with the new consensus weights. The primary summary covers 400–2,000 in steps of 100. Individual checkpoints from 100 onward remain in the export. This comparison measures cosine 1NN.

Run `job.sh` as an array over tasks 0–3 in the existing cluster study with the parent `weights.py`, then `python collect.py DIRECTORY_WITH_FOUR_EXPORTS` locally to reproduce the paired table. Pool hashes, noise hashes and order hashes are retained for each observation.

## Results

All four acquisitions finished (Slurm array 32743455). Gains below are paired mean accuracy differences in percentage points from 400–2,000 labels. The last column gives strict wins out of the 34 budget/pool pairs.

| Label source | Reference | Seed 20261207 | Seed 20261208 | Both seeds | Wins |
|---|---|---:|---:|---:|---:|
| Clean | MaxHerding | +0.104 | +0.005 | +0.054 | 21/34 |
| Clean | Original 1+u | +0.280 | +0.169 | +0.224 | 26/34 |
| Clean | Risk-only | +0.324 | +0.411 | +0.367 | 29/34 |
| CIFAR-100N | MaxHerding | +0.616 | +0.546 | +0.581 | 33/34 |
| CIFAR-100N | Original 1+u | −0.158 | −0.375 | −0.266 | 9/34 |
| CIFAR-100N | Risk-only | −0.551 | −0.471 | −0.511 | 8/34 |

On clean labels, the +1.177 point gain over original 1+u observed on two 5,000-image pools narrowed to +0.224 on these 40,000-image pools. The difference from MaxHerding was +0.054. On human labels, the consensus rule lost against the original 1+u and risk-only weights in both pools.
