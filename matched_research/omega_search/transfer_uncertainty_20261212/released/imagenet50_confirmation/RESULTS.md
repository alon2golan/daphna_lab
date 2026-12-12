# ImageNet50 BYOL · point confidence vs released U-Herding

40/40 additional native MLP comparisons complete. The original four budgets motivated this follow-up. Only the ten additional budgets per rate test whether that early pattern persists. The same noise draws and images are reused.

Each entry gives strict wins over paired cells and mean accuracy change in percentage points. A pending entry lacks one or more required pairs.

| Budgets | Symmetric noise | vs live margin | vs core three | vs all eight |
|---|---|---:|---:|---:|
| additional | 20% | 3/10, -0.20 | 9/10, +0.69 | 3/10, -0.20 |
| additional | 30% | 9/10, +2.10 | 10/10, +2.58 | 9/10, +1.66 |
| additional | 40% | 9/10, +1.18 | 4/10, +0.08 | 3/10, -0.13 |
| additional | 50% | 8/10, +0.87 | 9/10, +0.93 | 6/10, +0.23 |
| additional | 20–50% | 29/40, +0.99 | 32/40, +1.07 | 21/40, +0.39 |
| screen | 20% | 2/4, +0.45 | 3/4, +0.43 | 2/4, +0.00 |
| screen | 30% | 3/4, +1.60 | 3/4, +1.87 | 3/4, +1.08 |
| screen | 40% | 3/4, +0.62 | 2/4, +0.28 | 2/4, +0.00 |
| screen | 50% | 2/4, +0.46 | 2/4, +0.71 | 1/4, -0.08 |
| screen | 20–50% | 10/16, +0.78 | 10/16, +0.82 | 8/16, +0.25 |
| all | 20% | 5/14, -0.02 | 12/14, +0.61 | 5/14, -0.15 |
| all | 30% | 12/14, +1.96 | 13/14, +2.38 | 12/14, +1.49 |
| all | 40% | 12/14, +1.02 | 6/14, +0.13 | 5/14, -0.09 |
| all | 50% | 10/14, +0.75 | 11/14, +0.87 | 7/14, +0.14 |
| all | 20–50% | 39/56, +0.93 | 42/56, +1.00 | 29/56, +0.35 |

The live margin rerun uses the same A10 hardware and evaluator as point confidence. The eight published controls retain their archived U-Herding history. The core contains MaxHerding, full-pool U-Herding and ProbCover. The wider panel adds released U-Herding, calibrated ProbCover, TypiClust and original NPC and weighted NPC.

[Frozen design](PROTOCOL.md) · [Every pair](paired.csv) · [Totals and ties](summary.csv) · [Native measurements](accuracy.csv)
