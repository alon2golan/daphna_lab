# Angular target error in coverage acquisition

All eight 1,400-image orders and all matched readouts finished. Each bank has four new arms, comprising graph or raw angular error in MaxHerding or ProbCover. The comparison changes the target weight from one to half plus the angle between each target and its nearest selected raw anchor, divided by π. Clean and synthetic outcomes use the original clean test labels.

Each entry shows strict wins / budget cells and mean native MLP gain in percentage points. The common 100-label first round is included. The strongest reference is chosen separately for every paired condition, draw and budget from MaxHerding, classifier U-Herding and ProbCover.

| Bank | Arm | Symmetric 20–50% vs parent | Symmetric vs strongest | Clean vs strongest | Asymmetric 20–50% vs strongest | CIFAR-100N vs strongest |
|---|---|---:|---:|---:|---:|---:|
| CIFAR-100 SimCLR | graph_probcover | 0/16, -0.86 | 0/16, -0.89 | 1/4, +0.10 | 0/16, -1.01 | 1/4, -0.40 |
| CIFAR-100 SimCLR | raw_probcover | 0/16, -0.63 | 0/16, -0.66 | 1/4, -0.07 | 4/16, -0.12 | 0/4, -0.62 |
| CIFAR-100 SimCLR | graph_maxherding | 3/16, -0.61 | 0/16, -2.00 | 0/4, -1.26 | 0/16, -2.14 | 0/4, -1.90 |
| CIFAR-100 SimCLR | raw_maxherding | 6/16, -0.08 | 2/16, -1.47 | 0/4, -1.06 | 0/16, -2.46 | 0/4, -1.29 |
| STL-10 SimCLR | graph_probcover | 12/32, -0.11 | 2/32, -3.42 | 0/4, -1.08 | — | — |
| STL-10 SimCLR | raw_probcover | 16/32, +0.44 | 4/32, -2.88 | 0/4, -1.25 | — | — |
| STL-10 SimCLR | graph_maxherding | 15/32, +0.36 | 5/32, -1.90 | 1/4, -0.41 | — | — |
| STL-10 SimCLR | raw_maxherding | 11/32, -0.13 | 1/32, -2.39 | 0/4, -0.59 | — | — |

No arm passed the preselected symmetric replication rule on both datasets.

The 304 native arm scores include 76 common first-round points verified against original fits. All 1,064 raw 1NN outcomes and all four complete unit-parent acquisition replays were checked. The 4 native budgets and 14 1NN budgets share acquisition trajectories. CIFAR has one synthetic draw per family, while STL has two independent symmetric draws. The human-label result is reported separately.

[Frozen method, pseudocode and reference](PROTOCOL.md) · [CIFAR-100 scores and error calibration](cifar/RESULTS.md) · [STL-10 scores and error calibration](stl/RESULTS.md)
