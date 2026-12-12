# ImageNet50 BYOL · point confidence vs released U-Herding

0/40 additional native MLP comparisons complete. The original four budgets motivated this follow-up. Only the ten additional budgets per rate test whether that early pattern persists. The same noise draws and images are reused.

Each entry gives strict wins over paired cells and mean accuracy change in percentage points. A pending entry lacks one or more required pairs.

| Budgets | Symmetric noise | vs live margin | vs core three | vs all eight |
|---|---|---:|---:|---:|
| additional | 20% | pending (0/10) | pending (0/10) | pending (0/10) |
| additional | 30% | pending (0/10) | pending (0/10) | pending (0/10) |
| additional | 40% | pending (0/10) | pending (0/10) | pending (0/10) |
| additional | 50% | pending (0/10) | pending (0/10) | pending (0/10) |
| additional | 20–50% | pending (0/40) | pending (0/40) | pending (0/40) |
| screen | 20% | 2/4, +0.45 | 3/4, +0.43 | 2/4, +0.00 |
| screen | 30% | 3/4, +1.60 | 3/4, +1.87 | 3/4, +1.08 |
| screen | 40% | 3/4, +0.62 | 2/4, +0.28 | 2/4, +0.00 |
| screen | 50% | 2/4, +0.46 | 2/4, +0.71 | 1/4, -0.08 |
| screen | 20–50% | 10/16, +0.78 | 10/16, +0.82 | 8/16, +0.25 |
| all | 20% | pending (4/14) | pending (4/14) | pending (4/14) |
| all | 30% | pending (4/14) | pending (4/14) | pending (4/14) |
| all | 40% | pending (4/14) | pending (4/14) | pending (4/14) |
| all | 50% | pending (4/14) | pending (4/14) | pending (4/14) |
| all | 20–50% | pending (16/56) | pending (16/56) | pending (16/56) |

The live margin rerun uses the same A10 hardware and evaluator as point confidence. The eight published controls retain their archived U-Herding history. The core contains MaxHerding, full-pool U-Herding and ProbCover. The wider panel adds released U-Herding, calibrated ProbCover, TypiClust and original NPC and weighted NPC.

[Frozen design](PROTOCOL.md) · [Every pair](paired.csv) · [Totals and ties](summary.csv) · [Native measurements](accuracy.csv)
