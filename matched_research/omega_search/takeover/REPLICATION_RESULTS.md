# Takeover-weight confirmation on independent pools and noise

On the primary symmetric-noise domain, takeover gained **+1.16 pp** over MaxHerding, winning 29/40 paired comparisons. Both pool/noise draws exceeded the prespecified 1 pp mean threshold (+1.03, +1.30). The gain over risk-only was **+0.21 pp** (22/40), below the 0.5 pp incremental threshold. The full confirmation criterion was therefore missed.

Two new 5,000-image candidate draws used independently generated noise at each rate; CIFAR-100N remained the same human label vector. Five methods shared the initial 100 acquisitions and the same features, kernel, candidate pool, annotation vector and official 10,000-image clean test set. Except for its target weights, every arm used the native selector and the same cosine 1NN evaluation. All 2,000 evaluation rows are recorded, with acquisition-order hashes. The following means and wins use 400, 800, 1200, 1600 and 2000 labels. Positive numbers favor takeover.

| Domain | vs MaxHerding (wins) | vs risk-only (wins) | vs normalization-only (wins) | vs additive bootstrap (wins) |
|---|---:|---:|---:|---:|
| Clean | −0.54 (4/10) | +0.38 (7/10) | −0.36 (2/10) | +0.01 (6/10) |
| Symmetric 20–50% | +1.16 (29/40) | +0.21 (22/40) | +1.44 (37/40) | +0.46 (24/40) |
| Asymmetric 20–50% | +0.17 (22/40) | +0.17 (20/40) | +0.38 (27/40) | −0.01 (20/40) |
| CIFAR-100N | +0.35 (6/10) | −0.30 (5/10) | +1.18 (9/10) | −0.01 (5/10) |

| Symmetric noise | vs MaxHerding | vs risk-only | vs normalization-only | vs additive bootstrap |
|---|---:|---:|---:|---:|
| 20% | +0.70 | +0.27 | +0.88 | +0.35 |
| 30% | +1.04 | +0.44 | +1.64 | +0.41 |
| 40% | +1.81 | +0.42 | +1.24 | +0.84 |
| 50% | +1.11 | −0.27 | +1.99 | +0.24 |

| Symmetric budget | vs MaxHerding | vs risk-only | vs normalization-only | vs additive bootstrap |
|---|---:|---:|---:|---:|
| 400 | −0.78 | −1.31 | +0.68 | −1.09 |
| 800 | +0.17 | −0.60 | +1.18 | −0.33 |
| 1200 | +1.52 | +0.43 | +1.61 | +0.67 |
| 1600 | +2.20 | +1.06 | +1.86 | +1.27 |
| 2000 | +2.71 | +1.49 | +1.87 | +1.80 |

The higher-budget pattern is exploratory. At 1600 and 2000 labels, the method won every symmetric comparison against both MaxHerding and risk-only. The corresponding acquired fractions were 32% and 40% of this reduced pool. A full 45,000-image acquisition pool at 2000 labels has an acquired fraction of only 4.4%. Win counts are descriptive because the budgets are nested and all methods share the test set.
