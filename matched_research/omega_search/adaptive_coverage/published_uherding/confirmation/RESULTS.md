# The released U-Herding comparison replicated on both asymmetric draws

All 70 published-reference native evaluations and their independent cosine 1NN replays finished. Each full trajectory was regenerated from the draw's own ordinary purchases using the authors’ candidate sampling, adaptive bandwidth and calibrated margin.

| Candidate vs released U | First fresh asymmetric-40 draw, 17 budgets | Second fresh asymmetric-40 draw, 17 budgets | Clean, five budgets on head 101 / 202 | Fixed human, five budgets on head 101 / 202 |
|---|---:|---:|---:|---:|
| H | +3.97 (17 wins) | +1.86 (17 wins) | +0.53 (4), +0.68 (4) | +1.32 (5), +1.25 (5) |
| Center H(1+u) | +4.07 (17) | +1.41 (14) | +0.63 (5), +0.60 (5) | +1.63 (5), +1.71 (5) |
| Neighbor-weighted H | +4.11 (17) | +1.55 (17) | See paired export as cohorts finish | See paired export as cohorts finish |
| Plain ProbCover | +4.51 (17) | +1.14 (14) | +1.57 (5), +1.87 (5) | +0.80 (4), +0.77 (2) |

The released U-Herding comparator uses the same annotations, BYOL bank and downstream classifier as these methods. Its candidate cap, adaptive bandwidth and cold start also differ from the original fixed-kernel H. In the matched lab-kernel comparison H additionally had to beat Max and old 1+u at the same budget. It achieved 17/17 and 12/17 simultaneous wins on these two draws. [Matched candidate and published-reference scores](paired_summary.csv) · [All 70 published classifier checkpoints](accuracy.csv) · [Released source and configuration](../README.md)
