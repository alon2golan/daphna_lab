# Local learning progress in ProbCover

On clean ImageNet50 the native MLP gained 0.57 pp against plain ProbCover. The strongest core reference was still 10.00 pp ahead. No bank met the clean-data threshold.

| Native MLP, clean | vs ProbCover | vs best three | vs best eight |
|---|---:|---:|---:|
| CIFAR-100 BYOL | 0/4, −0.40 pp | 0/4, −0.40 pp | 0/4, −0.40 pp |
| CIFAR-100 SimCLR | 1/4, −0.19 pp | 1/4, −0.19 pp | 1/4, −0.30 pp |
| ImageNet50 BYOL | 3/4, +0.57 pp | 0/4, −10.00 pp | 0/4, −10.69 pp |

The [training-label diagnostic](DIAGNOSTIC.md) justified testing a new ProbCover acquisition trajectory. On the original banks, the resulting 1NN predictions lost to ordinary ProbCover and to the control that permutes the progress evidence across labeled positions.

| Raw 1NN, symmetric 20–50% | vs ProbCover | vs spatial permutation |
|---|---:|---:|
| CIFAR-100 BYOL | 0/56, −1.56 pp | 17/56, −0.39 pp |
| CIFAR-100 SimCLR | 3/56, −0.95 pp | 12/56, −0.57 pp |
| ImageNet50 BYOL | 4/56, −1.64 pp | 6/56, −1.57 pp |

Each cell gives strict wins and mean percentage-point change. The 1NN table uses fourteen budgets and four symmetric rates. All 58 original selection trajectories are complete, giving 812 secondary checkpoints. The shared 100-label first batch is included. The 56 comparisons reuse images and a single seed.

The primary classifier decision uses the native 300-epoch MLP at 100, 400, 800 and 1,400 labels. [Native decisions](native_gate.csv) retain pending rows until all four checkpoints exist. Each rate needs three strict wins and +0.50 pp over the best of MaxHerding, full-pool U-Herding and ProbCover. Follow-up requires a clean pass or three of four symmetric rates. [Paired scores](acquisition_pairs.csv) and [regime summaries](summary.csv) keep CIFAR-100N and synthetic noise separate. [Method and diagnostic rule](PROTOCOL.md).

The first fit jobs stopped during module import. A [shared repair and refresh procedure](../directional_label_weight_20261212/RESULTS.md#recovery) keeps all measured trajectories and the original evaluator.

| Bank | Orders | Original fit | First repaired fit | Remaining repaired fits |
|---|---:|---:|---:|---:|
| BYOL | 32914258 | 32914259 | 32915338 | 32915339 |
| SimCLR | 32914260 | 32914261 | 32915340 | 32915341 |
| ImageNet50 | 32914289 | 32914290 | 32915342 | 32915343 |
