# Do class counts improve the final test prediction?

The adaptive weight adds little over the direct supervised prototype on clean data. A fixed equal average is competitive or better. The proposed count rule fails its clean advancement criterion.

[Design and formula](PROTOCOL.md) · [Parent experiment](../RESULTS.md)

## Same supervised local classifier

| Feature bank | Labels | vs direct | vs C&S | vs equal average | vs stronger endpoint per cell | vs best of eight native |
|---|---|---:|---:|---:|---:|---:|
| CIFAR-100 BYOL | Clean | 10/14, +0.12 | 14/14, +1.96 | 1/14, -0.06 | 10/14, +0.12 | 14/14, +3.88 |
| CIFAR-100 BYOL | Symmetric | 55/56, +0.20 | 28/56, -0.04 | 6/56, -0.45 | 27/56, -0.34 | 55/56, +4.54 |
| CIFAR-100 BYOL | Asymmetric | 43/56, +0.11 | 51/56, +0.93 | 11/56, -0.14 | 39/56, +0.06 | 50/56, +3.15 |
| CIFAR-100 BYOL | CIFAR-100N | 13/14, +0.17 | 12/14, +0.65 | 2/14, -0.22 | 11/14, +0.10 | 14/14, +5.76 |
| CIFAR-100 SimCLR | Clean | 11/14, +0.14 | 14/14, +1.52 | 5/14, -0.08 | 11/14, +0.07 | 14/14, +3.66 |
| CIFAR-100 SimCLR | Symmetric | 56/56, +0.23 | 18/56, -0.56 | 5/56, -0.40 | 18/56, -0.69 | 55/56, +3.83 |
| CIFAR-100 SimCLR | Asymmetric | 40/56, +0.11 | 41/56, +0.84 | 18/56, -0.05 | 25/56, -0.10 | 44/56, +2.52 |
| CIFAR-100 SimCLR | CIFAR-100N | 14/14, +0.21 | 8/14, +0.21 | 1/14, -0.31 | 8/14, -0.30 | 14/14, +5.34 |
| ImageNet50 | Clean | 6/14, +0.09 | 13/14, +1.75 | 7/14, +0.01 | 5/14, -0.05 | 10/14, +1.49 |
| ImageNet50 | Symmetric | 42/56, +0.22 | 20/56, -0.69 | 0/56, -0.74 | 12/56, -1.05 | 56/56, +7.37 |
| ImageNet50 | Asymmetric | 32/56, +0.13 | 26/56, -0.23 | 1/56, -0.54 | 10/56, -0.68 | 53/56, +5.33 |

The primary score is (1−k/B)p + (k/B)q, where p is the direct prototype softmax, q the C&S extension and k the number of observed classes among B labels. All four readouts reuse the exact same p and q for every query.

Each entry gives strict wins over paired cells and the mean test accuracy difference in percentage points. Each bank has 14 nested budgets from 100 to 1,400 labels, one original annotation draw, and a fixed clean test set. Each synthetic family pools four separately reported rates (20, 30, 40 and 50%). CIFAR-100N uses fixed official human labels on the same features. The eight native pipelines are MaxHerding, U-Herding, released U-Herding, ProbCover, calibrated ProbCover, TypiClust and both original NPC pipeline variants. These use their own label histories and classifiers. The controlled comparisons within a job use one MaxHerding history and graph for every arm.

## Same adaptive rule with different covariance

| Feature bank | Labels | vs local | vs global | vs earlier panel | vs all measured controls |
|---|---|---:|---:|---:|---:|
| CIFAR-100 BYOL | Clean | 13/14, +0.71 | 14/14, +0.99 | 12/14, +0.52 | 0/14, -0.18 |
| CIFAR-100 BYOL | Symmetric | 12/56, -0.80 | 56/56, +0.54 | 14/56, -1.16 | 0/56, -1.67 |
| CIFAR-100 BYOL | Asymmetric | 18/56, -0.09 | 56/56, +0.63 | 9/56, -0.76 | 0/56, -0.92 |
| CIFAR-100 BYOL | CIFAR-100N | 0/14, -0.48 | 14/14, +0.51 | 0/14, -0.65 | 0/14, -0.76 |
| CIFAR-100 SimCLR | Clean | 14/14, +1.06 | 12/14, +0.15 | 12/14, +0.09 | 0/14, -0.33 |
| CIFAR-100 SimCLR | Symmetric | 41/56, +0.25 | 23/56, -0.04 | 25/56, -0.29 | 0/56, -1.08 |
| CIFAR-100 SimCLR | Asymmetric | 54/56, +0.50 | 24/56, +0.03 | 7/56, -0.68 | 0/56, -0.87 |
| CIFAR-100 SimCLR | CIFAR-100N | 13/14, +0.43 | 8/14, +0.03 | 9/14, -0.001 | 0/14, -0.77 |
| ImageNet50 | Clean | 14/14, +1.07 | 14/14, +1.66 | 9/14, +0.29 | 1/14, -0.31 |
| ImageNet50 | Symmetric | 16/56, -0.44 | 56/56, +2.60 | 16/56, -0.60 | 0/56, -1.58 |
| ImageNet50 | Asymmetric | 11/56, -0.49 | 56/56, +1.78 | 8/56, -1.32 | 1/56, -1.68 |

The earlier panel is the one used in the [standalone covariance study](../../within_scatter_prototypes_20261212/RESULTS.md). It includes the older C&S and prototype blends only at the four original screen budgets. The last column adds the complete standalone, parent graph and current control panels at every budget.

## Equal average as a sensitivity check

This was the fixed control. Its comparisons below are descriptive follow-up analyses.

| Feature bank | Labels | vs direct | vs local 50/50 | vs global 50/50 | vs earlier panel with expanded C&S |
|---|---|---:|---:|---:|---:|
| CIFAR-100 BYOL | Clean | 12/14, +0.18 | 12/14, +0.63 | 14/14, +0.81 | 12/14, +0.58 |
| CIFAR-100 BYOL | Symmetric | 56/56, +0.66 | 14/56, -0.63 | 54/56, +0.34 | 16/56, -0.91 |
| CIFAR-100 BYOL | Asymmetric | 51/56, +0.25 | 18/56, -0.10 | 53/56, +0.45 | 12/56, -0.63 |
| CIFAR-100 BYOL | CIFAR-100N | 14/14, +0.39 | 2/14, -0.31 | 14/14, +0.36 | 1/14, -0.43 |
| CIFAR-100 SimCLR | Clean | 12/14, +0.22 | 14/14, +0.98 | 9/14, +0.05 | 11/14, +0.13 |
| CIFAR-100 SimCLR | Symmetric | 56/56, +0.63 | 50/56, +0.40 | 11/56, -0.15 | 21/56, -0.47 |
| CIFAR-100 SimCLR | Asymmetric | 44/56, +0.16 | 54/56, +0.50 | 20/56, -0.12 | 12/56, -0.70 |
| CIFAR-100 SimCLR | CIFAR-100N | 14/14, +0.52 | 13/14, +0.51 | 4/14, -0.06 | 8/14, -0.09 |
| ImageNet50 | Clean | 6/14, +0.08 | 14/14, +0.92 | 14/14, +0.94 | 8/14, +0.22 |
| ImageNet50 | Symmetric | 56/56, +0.95 | 24/56, -0.20 | 55/56, +1.33 | 30/56, -0.43 |
| ImageNet50 | Asymmetric | 55/56, +0.67 | 15/56, -0.30 | 53/56, +1.10 | 12/56, -0.93 |

The full-budget advancement rule passes in 0 bank and condition combinations, counting individual rates and pooled families separately. Recounted 4,872 prediction vectors from 406 cells. The 2,436 replays differed by at most 1 test image. Cross-job differences occurred for imagenet50 sym50 at 300. All endpoint comparisons in the table use freshly computed scores from the same job.

The same graph and extension weights are shared by every method in a cell. Across separate jobs GPU models can resolve near-equal cosine values differently. The [graph hashes](audit.csv) make those differences visible. The strongest comparison is a per-cell maximum for context, so its identity can vary by budget.

The 95% intervals average each test image’s paired correctness changes across all included budgets and rates before estimating a class-stratified standard error across test images. They condition on one label history. They do not quantify uncertainty across new acquisitions or label-noise draws.

[Per-budget accuracies](accuracy.csv) · [Paired differences](paired.csv) · [All rates and budget windows](summary.csv) · [Fixed-history test-image intervals](intervals.csv) · [Decision checks](gates.csv) · [Replay verification](verification.json)

[Control sensitivity differences](sensitivity.csv) · [Reproduction steps](../RESULTS.md#reproduction)
