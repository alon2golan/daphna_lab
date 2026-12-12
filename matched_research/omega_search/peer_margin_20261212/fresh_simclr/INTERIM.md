# First completed symmetric-noise trajectories

This was the intermediate snapshot on December 12. The [completed study](RESULTS.md) now includes all ten settings, the rescue ablation and all ten ordered U-Herding replays.

All four original full-pool U-Herding and signed peer trajectories on the independently extracted CIFAR-100 SimCLR bank have primary test scores. At the changed native MLP budgets 400, 800 and 1,400, the signed rule beat its U parent in 9/12 paired cells by +0.24 percentage points on average. It beat the strongest per-budget MaxHerding, U-Herding or ProbCover in 1/12 cells, with a −1.08-point mean. Including the common first 100 gives 9/16 at +0.18 vs U and 1/16 at −1.35 vs the best. The original U replays to every budget are still running alongside the rescue ablations and other conditions.

At 800 labels, the graph was correct on 25.9%, 28.8% and 25.7% of currently unlabeled disagreement targets on clean, symmetric 40% and symmetric 50%, respectively. The student was correct on 18.5%, 10.6% and 8.9%. These diagnostic counts use benchmark truth retrospectively, without feeding truth into acquisition. The clean native curve also missed the published-reference gate at every changed budget (−0.47 pp mean).

[All paired cells available so far](paired.csv) · [Frozen formulas](../PROTOCOL.md) · [Run and resume information](HANDOFF.md)
