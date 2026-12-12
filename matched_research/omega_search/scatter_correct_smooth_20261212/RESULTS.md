# Supervised local covariance in Correct & Smooth

The update helps against ordinary local prototypes on clean data. It trails the stronger global-prototype parent on both CIFAR banks and gains only 0.13 percentage points on ImageNet50. The direct supervised prototype outperforms the graph extension on all three banks on average.

[Design and formula](PROTOCOL.md) · [Follow-up with a direct test prediction](class_count_mix/RESULTS.md)

## Fixed MaxHerding labels and graph

| Feature bank | Labels | vs local C&S | vs global C&S | vs best of the two | vs supervised global C&S | vs shuffled C&S | vs direct supervised local |
|---|---|---:|---:|---:|---:|---:|---:|
| CIFAR-100 BYOL | Clean | 12/14, +0.58 | 4/14, -0.16 | 4/14, -0.16 | 0/14, -0.31 | 6/14, +0.03 | 0/14, -1.83 |
| CIFAR-100 BYOL | Symmetric | 22/56, -0.24 | 17/56, -0.17 | 8/56, -0.40 | 23/56, -0.05 | 17/56, -0.15 | 33/56, +0.24 |
| CIFAR-100 BYOL | Asymmetric | 24/56, -0.03 | 17/56, -0.16 | 12/56, -0.24 | 7/56, -0.19 | 23/56, -0.06 | 10/56, -0.82 |
| CIFAR-100 BYOL | CIFAR-100N | 9/14, +0.02 | 3/14, -0.18 | 3/14, -0.20 | 1/14, -0.19 | 7/14, -0.05 | 5/14, -0.49 |
| CIFAR-100 SimCLR | Clean | 13/14, +0.30 | 2/14, -0.21 | 2/14, -0.21 | 1/14, -0.29 | 6/14, -0.07 | 3/14, -1.38 |
| CIFAR-100 SimCLR | Symmetric | 52/56, +0.32 | 6/56, -0.18 | 6/56, -0.18 | 12/56, -0.14 | 17/56, -0.05 | 41/56, +0.79 |
| CIFAR-100 SimCLR | Asymmetric | 41/56, +0.26 | 10/56, -0.24 | 9/56, -0.25 | 6/56, -0.25 | 17/56, -0.13 | 18/56, -0.72 |
| CIFAR-100 SimCLR | CIFAR-100N | 14/14, +0.47 | 1/14, -0.16 | 1/14, -0.16 | 2/14, -0.21 | 4/14, -0.06 | 6/14, -0.01 |
| ImageNet50 | Clean | 13/14, +0.56 | 10/14, +0.13 | 10/14, +0.13 | 5/14, -0.07 | 13/14, +0.32 | 2/14, -1.66 |
| ImageNet50 | Symmetric | 34/56, -0.003 | 34/56, +0.21 | 20/56, -0.15 | 32/56, +0.26 | 33/56, +0.01 | 38/56, +0.91 |
| ImageNet50 | Asymmetric | 29/56, +0.11 | 25/56, +0.09 | 11/56, -0.19 | 21/56, -0.06 | 27/56, +0.11 | 31/56, +0.36 |

Each entry gives strict wins over paired cells and the mean test accuracy difference in percentage points. Each bank has 14 nested budgets from 100 to 1,400 labels, one original annotation draw, and a fixed clean test set. Each synthetic family pools four separately reported rates (20, 30, 40 and 50%). CIFAR-100N uses fixed official human labels on the same features. The eight native pipelines are MaxHerding, U-Herding, released U-Herding, ProbCover, calibrated ProbCover, TypiClust and both original NPC pipeline variants. These use their own label histories and classifiers. The controlled comparisons within a job use one MaxHerding history and graph for every arm.

## Wider comparisons

| Feature bank | Labels | vs best of four C&S parents | vs diffusion | vs best of eight native | vs strongest complete |
|---|---|---:|---:|---:|---:|
| CIFAR-100 BYOL | Clean | 4/14, -0.16 | 9/14, -0.002 | 14/14, +1.93 | 0/14, -2.04 |
| CIFAR-100 BYOL | Symmetric | 7/56, -0.69 | 45/56, +0.88 | 56/56, +4.58 | 0/56, -1.15 |
| CIFAR-100 BYOL | Asymmetric | 12/56, -0.26 | 33/56, -0.05 | 45/56, +2.22 | 1/56, -1.49 |
| CIFAR-100 BYOL | CIFAR-100N | 3/14, -0.20 | 9/14, +0.07 | 14/14, +5.11 | 0/14, -1.18 |
| CIFAR-100 SimCLR | Clean | 2/14, -0.21 | 11/14, +0.59 | 14/14, +2.14 | 0/14, -1.80 |
| CIFAR-100 SimCLR | Symmetric | 6/56, -0.18 | 55/56, +2.47 | 56/56, +4.39 | 6/56, -0.29 |
| CIFAR-100 SimCLR | Asymmetric | 9/56, -0.25 | 25/56, -0.22 | 43/56, +1.68 | 3/56, -1.32 |
| CIFAR-100 SimCLR | CIFAR-100N | 1/14, -0.16 | 14/14, +1.02 | 14/14, +5.13 | 0/14, -0.61 |
| ImageNet50 | Clean | 10/14, +0.13 | 13/14, +0.54 | 4/14, -0.25 | 0/14, -1.99 |
| ImageNet50 | Symmetric | 20/56, -0.15 | 54/56, +1.80 | 54/56, +8.06 | 12/56, -0.55 |
| ImageNet50 | Asymmetric | 8/56, -0.30 | 33/56, +0.23 | 51/56, +5.56 | 1/56, -1.13 |

Both parent heads use the released autoscale implementation with 0.87/0.81 and 50 steps per stage. The additional two parents use symmetric 0.99/0.99 with 20 steps. The complete panel also includes the native pipelines, diffusion, local and global and supervised prototype classifiers, the permuted scatter control, SimpleShot, Ledoit–Wolf LDA and ridge RDA.

The full-budget advancement rule passes in 0 bank and condition combinations, counting individual rates and pooled families separately. Recounted 2,842 prediction vectors from 406 cells. All 2,494 archived accuracies reproduced exactly.

The same graph and extension weights are shared by every method in a cell. Across separate jobs GPU models can resolve near-equal cosine values differently. The [graph hashes](audit.csv) make those differences visible. The strongest comparison is a per-cell maximum for context, so its identity can vary by budget.

The 95% intervals average each test image’s paired correctness changes across all included budgets and rates before estimating a class-stratified standard error across test images. They condition on one label history. They do not quantify uncertainty across new acquisitions or label-noise draws.

[Per-budget accuracies](accuracy.csv) · [Paired differences](paired.csv) · [All rates and budget windows](summary.csv) · [Fixed-history test-image intervals](intervals.csv) · [Decision checks](gates.csv) · [Replay verification](verification.json)

## Reproduction

On Phoenix, place this directory alongside the pinned parent studies, preserving their feature banks, caches, labels and authors’ source. Run `bash submit.sh`, then `bash class_count_mix/submit.sh`. After the jobs finish use `bash sync.sh` from this directory locally and run `python3 report.py`, `python3 class_count_mix/summarize.py` and `python3 write_results.py` in that order. The prediction bundles remain on Phoenix and in the local ignored bank directories. Their digests are in [files.csv](files.csv).
