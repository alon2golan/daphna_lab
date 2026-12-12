# Flip-weighted ProbCover

Use the same frozen SimCLR encoder twice, once on each training image and once on its horizontal mirror. The canonical image and all its candidate representative images undergo the same transformation. Only canonical features enter the classifier or coverage balls.

1. Starting from the currently labeled set, let ordinary ProbCover provisionally select the next 100 images. Keep their labels hidden.
2. For each training target, find its nearest provisional or previously labeled center in each view. Give the target weight one when the center identity agrees and one half otherwise.
3. Return to the labeled set, run ordinary ProbCover again with those fixed target weights, and label exactly its 100 real choices. Repeat. The new score for candidate $i$ is $\sum_{j \,\text{newly covered by } i}(1+\mathbf{1}[a_j=a_j^\prime])/2$.

[Prospective protocol and exact controls](PROTOCOL.md) · [Prior work](RELATED.md).

## Native 300-epoch MLP

The primary four budgets are 100, 400, 800 and 1,400. Entries show strict wins/comparisons and mean paired accuracy gain. The strongest method is determined per checkpoint. CIFAR uses the native 5,000-image fixed validation split for epoch selection. STL uses the original final epoch. All arms within each comparison use the same backend and seed.

| Bank and condition | vs original ProbCover | vs 13-neighbor weights | vs permuted weights | vs best three native methods | vs full registered panel |
|---|---:|---:|---:|---:|---:|
| CIFAR-100 clean | 1/4, +0.10 pp | 1/4, -0.10 pp | 4/4, +0.30 pp | 1/4, +0.10 pp | 0/4, -0.35 pp |
| CIFAR-100 symmetric 20–50% | 4/16, -0.23 pp | 5/16, -0.53 pp | 13/16, +0.70 pp | 4/16, -0.27 pp | 2/16, -0.70 pp |
| CIFAR-100 asymmetric 20–50% | 5/16, -0.22 pp | 6/16, -0.45 pp | 9/16, -0.03 pp | 5/16, -0.22 pp | 1/16, -0.74 pp |
| CIFAR-100N human | 3/4, +0.54 pp | 3/4, +0.35 pp | 3/4, +0.23 pp | 1/4, -0.45 pp | 0/4, -0.76 pp |
| STL-10 clean | 2/4, -0.06 pp | 2/4, -0.36 pp | 1/4, -0.27 pp | 0/4, -1.04 pp | 0/4, -1.12 pp |
| STL-10 symmetric, draw 21 | 9/16, +0.08 pp | 8/16, -0.28 pp | 8/16, -0.57 pp | 0/16, -3.97 pp | 0/16, -6.11 pp |
| STL-10 symmetric, draw 22 | 4/16, -0.34 pp | 11/16, +0.72 pp | 15/16, +1.51 pp | 1/16, -2.92 pp | 0/16, -4.10 pp |
| STL-10 asymmetric, draw 21 | 3/16, -0.38 pp | 11/16, +0.17 pp | 12/16, +0.81 pp | 0/16, -1.96 pp | 0/16, -2.80 pp |
| STL-10 asymmetric, draw 22 | 5/16, -0.29 pp | 5/16, -1.08 pp | 2/16, -0.86 pp | 0/16, -5.87 pp | 0/16, -6.41 pp |

The three native acquisition references are MaxHerding, classifier-based full-pool U-Herding and ordinary ProbCover. The final column additionally requires the original released adaptive-bandwidth U-Herding, released TypiClust, and both weight controls at the exact same checkpoint. NPC and separately calibrated ProbCover are outside this registered panel. The early CPU rows below are separate from the headline GPU panel.

Frozen advancement criterion. CIFAR clean failed, CIFAR symmetric failed, STL clean failed, STL symmetric draw 21 failed, STL symmetric draw 22 failed. A symmetric draw can already fail when too few untested rates remain to reach the required three of four.

## Replay and all 14 budget checkpoints

All 50,000 CIFAR-100 and 5,000 STL-10 canonical training rows matched the archived features exactly, and both unit-weight selectors reproduced all 1,400 original ProbCover indices. The selection pools contained only the eligible 45,000 CIFAR or 5,000 STL training rows. CIFAR used the official fixed human labels with full-row alignment.

| Bank and condition | 1NN vs ordinary ProbCover | MLP vs ordinary ProbCover | MLP vs 13-neighbor | MLP vs best three | MLP vs full panel |
|---|---:|---:|---:|---:|---:|
| cifar, clean, draw 0 | 3/14, -0.07 pp | 7/14, +0.07 pp | 8/14, +0.08 pp | 6/14, +0.01 pp | 3/14, -0.23 pp |
| cifar, symmetric, draw 2026121203 | 32/56, +0.01 pp | 22/56, -0.08 pp | 18/56, -0.44 pp | 21/56, -0.14 pp | 8/56, -0.65 pp |
| cifar, asymmetric, draw 2026121203 | 25/56, +0.03 pp | 20/56, -0.12 pp | 14/56, -0.45 pp | 19/56, -0.18 pp | 7/56, -0.68 pp |
| cifar, cifar100n, draw 0 | 11/14, +0.22 pp | 12/14, +0.55 pp | 9/14, +0.19 pp | 2/14, -0.64 pp | 0/14, -0.82 pp |
| stl, clean, draw -1 | 1/14, -0.12 pp | 6/14, -0.04 pp | 8/14, -0.09 pp | 0/14, -1.09 pp | 0/14, -1.12 pp |
| stl, symmetric, draw 21 | 18/56, -0.14 pp | 37/56, +0.18 pp | 23/56, -0.34 pp | 1/56, -3.87 pp | 1/56, -5.68 pp |
| stl, symmetric, draw 22 | 5/56, -0.45 pp | 14/56, -0.37 pp | 41/56, +0.71 pp | 1/56, -3.00 pp | 0/56, -4.12 pp |
| stl, asymmetric, draw 21 | 2/56, -0.57 pp | 16/56, -0.44 pp | 38/56, +0.32 pp | 2/56, -1.69 pp | 1/56, -2.67 pp |
| stl, asymmetric, draw 22 | 19/56, -0.30 pp | 17/56, -0.38 pp | 16/56, -1.17 pp | 0/56, -5.88 pp | 0/56, -6.51 pp |

The same native fits also compare the earlier 13-neighbor control directly with ProbCover and the strongest per-budget published method. [Secondary paired results for the 13-neighbor control](neighbor_control.csv).

The two independent CPU checks at 400 CIFAR labels use the same original native code within all four arms. Clean accuracy was 43.17% unit, 44.28% flip, 44.40% 13-neighbor, and 43.43% permutation. At 40% symmetric noise it was 30.83%, 30.24%, 31.87%, and 30.52%, respectively. The remote common GPU experiment is evaluated separately.

## What the agreement measured

On the already fixed orders, compare a still-uncovered training target’s true class with that of its nearest provisional or labeled center. Exclude the provisional centers themselves. A higher AUC means the score better separates correct class matches from mismatches. The selection code never used the clean classes. [Post-hoc diagnostic](DIAGNOSTIC.md).

| Bank and budget | Same class when mirror agrees | Same class when mirror changes center | Mirror AUC | 13-neighbor AUC |
|---|---:|---:|---:|---:|
| CIFAR-100, 100 | 39.2% | 14.5% | 0.567 | 0.800 |
| CIFAR-100, 1,400 | 36.6% | 26.7% | 0.545 | 0.664 |
| STL-10, 100 | 79.4% | 68.5% | 0.533 | 0.683 |
| STL-10, 1,400 | 69.4% | 63.0% | 0.528 | 0.574 |

On both banks mirror agreement identified easier targets, and the existing neighbor score ranked correct assignments better at every measured checkpoint.

[Per-budget pairs](paired.csv) · [Completions by method and backend](coverage.csv) · [All regime summaries](summary.csv).
