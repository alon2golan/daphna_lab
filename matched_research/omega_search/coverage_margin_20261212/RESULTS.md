# Clean acquisition results with the original classifier

Exploratory results on one seed. These arms were picked after looking at the four screening budgets. Each row uses the same weight along the entire curve. Different rows are different methods. No switch between weights is counted as a single win.

Entries give strict wins / measured budgets and the mean gain in percentage points. Ties count in the denominator. The main three are MaxHerding, full-pool classifier U-Herding and ProbCover. The wider eight add released U-Herding, purity-calibrated ProbCover, TypiClust, NPC and Weighted NPC. The strongest reference is recomputed at each budget. The ten additional budgets omit the original screening points of 100, 400, 800 and 1,400. They use the same nested selections and test images, so they cannot establish replication.

| Bank | Weight | MLP vs three | MLP vs eight | Ten additional vs three | MLP vs ablation | 1NN vs three |
|---|---|---:|---:|---:|---:|---:|
| CIFAR-100 BYOL | ProbCover × prototype regret | 13/14, +0.83 | 13/14, +0.83 | 10/10, +0.97 | total_pc 12/14, +0.59 | 4/14, -0.17 |
| CIFAR-100 SimCLR | ProbCover × shared adjusted margin | 13/14, +1.08 | 13/14, +0.97 | 10/10, +1.15 | shared_pc 11/14, +0.37 | 8/14, +0.40 |
| ImageNet50 BYOL | Full-pool U-Herding × adjusted margin | 12/14, +0.63 | 9/14, +0.03 | 9/10, +0.62 | pair_margin 8/14, +0.20 | 1/14, -1.23 |
| ImageNet50 BYOL | Released U-Herding × adjusted margin | 12/14, +0.63 | 9/14, +0.02 | 9/10, +0.54 | paired_margin 9/14, +0.03 | 2/14, -1.63 |

The ablations are total disagreement without subtracting irreducible error, shared coverage without uncertainty, top-two uncertainty without background removal, and the released unmodified margin replay. The first 100 are identical to each original parent. All arms retain every labeled image. Local prototypes in the first row affect selection only.

[All arms, heads and ablations](family.csv) · [Synthetic rates and human CIFAR-100N kept separate](current.csv) · [Per-budget paired scores](leads.csv)
