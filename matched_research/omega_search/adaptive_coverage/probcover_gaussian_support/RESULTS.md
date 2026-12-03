# Gaussian uncovered support after ProbCover’s first 100 purchases

With identical first purchases, the per-pick Gaussian score gained **0.08 percentage points over published ProbCover**, winning 25 of 50 native classifier comparisons. Only official CIFAR-100N and asymmetric 40% met the registered condition threshold. Neither synthetic family qualified. On clean labels the candidate lost at all five budgets. The first batch alone cannot explain its earlier clean deficit.

Each entry gives mean native accuracy gain in percentage points and strict wins at 400, 800, 1,200, 1,600 and 2,000 labels. Per-pick refresh updates the uncovered-neighbor counts after each choice. The frozen control updates them once per batch of 100.

| Training labels | Per-pick vs ProbCover | Frozen vs ProbCover | Per-pick vs frozen |
|---|---:|---:|---:|
| Clean | −1.14 (0/5) | −0.87 (1/5) | −0.26 (2/5) |
| Official CIFAR-100N | +0.75 (4/5) | +0.96 (4/5) | −0.21 (2/5) |
| Symmetric 20% | −0.83 (1/5) | −0.48 (1/5) | −0.35 (1/5) |
| Symmetric 30% | −0.15 (2/5) | +0.30 (3/5) | −0.45 (1/5) |
| Symmetric 40% | −1.00 (0/5) | −0.82 (1/5) | −0.17 (1/5) |
| Symmetric 50% | +0.13 (3/5) | +0.99 (4/5) | −0.86 (1/5) |
| Asymmetric 20% | +0.34 (4/5) | +0.49 (4/5) | −0.15 (2/5) |
| Asymmetric 30% | +0.54 (3/5) | +0.73 (4/5) | −0.19 (2/5) |
| Asymmetric 40% | +1.36 (5/5) | +0.84 (4/5) | +0.52 (4/5) |
| Asymmetric 50% | +0.84 (3/5) | +0.32 (3/5) | +0.52 (5/5) |

The per-pick update averaged −0.16 against the frozen score (21/50). Replacing the previous MaxHerding first batch with the paper ProbCover first batch improved native accuracy by +0.68 for the per-pick score (35/50) and +0.72 for the frozen score (42/50). The per-pick arm gained +1.92, +1.44 and +1.51 against the lab MaxHerding, fixed-bandwidth U-Herding and original 1+u arms, respectively. These contextual comparisons change the first 100 purchases.

With cosine 1NN, each candidate lost to published ProbCover in all 170 comparisons from 400 to 2,000 labels. Average differences were −2.41 pp for both. The release reproduced all 2,000 ordered reference purchases. The native results use one feature pool, one acquisition seed and one noise draw per synthetic setting. [Frozen protocol and prior work](PROTOCOL.md) · [Reference-order verification](gate.json) · [Absolute accuracy](accuracy.csv) · [All paired budgets](paired.csv) · [Condition and family thresholds](summary.csv)
