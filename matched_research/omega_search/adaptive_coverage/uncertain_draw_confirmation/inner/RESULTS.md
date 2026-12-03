# Independent confirmation of neighbor-level uncertainty

Moving the uncertainty factor inside the neighborhood sum did not show a repeatable native gain over the simpler weights. All 140 native MLP checkpoints and all 140 independent cosine 1NN checkpoints completed. The six introductory checkpoints are excluded from the 134 prespecified comparisons per classifier. The primary two 17-budget curves and broader five-budget head folds are separate analyses. [Protocol](PROTOCOL.md)

| Native MLP comparison | Asym40 draw 1, 17 budgets | Asym40 draw 2, 17 budgets | All ten settings and both fresh head folds, 100 cells |
|---|---:|---:|---:|
| Inner minus MaxHerding | +1.57 | +0.34 | +0.81 (80 wins) |
| Inner minus lab U | +2.20 | +0.83 | +0.30 (57 wins) |
| Inner minus original 1+u | +2.08 | +0.71 | +0.55 (69 wins) |
| Inner minus plain H | +0.14 | −0.32 | +0.11 (56 wins) |
| Inner minus outer H(1+u) | +0.04 | +0.14 | −0.07 (46 wins) |
| Inner minus released ProbCover | −0.41 | +0.41 | −0.13 (45 wins) |

All numbers are average percentage-point changes in accuracy. The two asymmetric-40 draws had 17/17 and 9/17 simultaneous wins over the three herding controls. No clean, human or synthetic setting passed the five-budget herding threshold on both fresh folds. Across the two fixed long draws, the conditional test-image bootstrap interval was [−0.28, +0.10] for inner minus H and [−0.06, +0.24] for inner minus the outer placement. No family passed the preregistered incremental-placement test. [Checkpoints](paired_cells.csv) · [Per-fold summaries](paired_summary.csv) · [Decision table](decisions.csv) · [Conditional intervals](paired_intervals.csv)

On official CIFAR-100N the inner method beat released ProbCover by +0.55 and +0.85 across the two heads, four wins in five at each. It changed by −0.28 and −0.09 against the outer rule. Both heads used the same fixed human annotations and purchase history. The independent five-budget 1NN differences were +1.06 vs Max, +0.94 vs lab U, +0.55 vs 1+u, +0.26 vs H, −0.06 vs outer and −1.87 vs ProbCover. [Native scores](accuracy.csv) · [Independent cosine scores](one_nn.csv)
