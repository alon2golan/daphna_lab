# Directional label weighting

All 464 native and 1,624 raw 1NN scores passed the membership checks. Two of 58 candidate, bank and annotation combinations met the per-condition threshold. Both were asymmetric BYOL cases. No bank met the clean or multi-rate advancement criterion.

Neither arm met the native clean-data threshold on any bank. On CIFAR-100 BYOL the directional MaxHerding variant beat MaxHerding at all three budgets after the shared start but trailed the best core reference by 2.63 pp on average.

| Native MLP, clean | Directional vs MaxHerding | Same arm vs best three | Directional vs ProbCover | Same arm vs best three |
|---|---:|---:|---:|---:|
| CIFAR-100 BYOL | 3/4, +0.27 pp | 0/4, −2.63 pp | 2/4, +0.17 pp | 2/4, +0.17 pp |
| CIFAR-100 SimCLR | 1/4, −0.23 pp | 0/4, −1.02 pp | 1/4, −0.22 pp | 1/4, −0.22 pp |
| ImageNet50 BYOL | 1/4, −0.27 pp | 0/4, −1.19 pp | 2/4, +0.80 pp | 0/4, −9.77 pp |

Across symmetric 20–50% noise, neither variant beat the best of eight on any of the 16 checkpoints per bank. The tables compare each variant to its corresponding parent and the strongest of the three core references.

| Native MLP, symmetric 20–50% | Directional vs MaxHerding | Same arm vs best three | Directional vs ProbCover | Same arm vs best three |
|---|---:|---:|---:|---:|
| CIFAR-100 BYOL | 5/16, +0.07 pp | 0/16, −2.53 pp | 1/16, −0.76 pp | 1/16, −0.94 pp |
| CIFAR-100 SimCLR | 8/16, +0.15 pp | 1/16, −1.09 pp | 2/16, −0.48 pp | 1/16, −0.63 pp |
| ImageNet50 BYOL | 5/16, −0.98 pp | 0/16, −1.89 pp | 3/16, −0.78 pp | 0/16, −8.73 pp |

At 40% and 50% asymmetric noise on BYOL, directional ProbCover won three of four budgets at each rate against the core (+0.765 and +0.913 pp). Against all eight it won two and three (+0.095 and +0.633 pp). Both lower rates and all four SimCLR rates lost on average to the eight. This isolated result falls short of the multi-rate requirement.

On the official CIFAR-100N labels, directional ProbCover gained 0.38 pp over its parent on BYOL (3/4) and 0.175 pp on SimCLR (2/4). Against the best of eight these became −0.843 and −1.02 pp. Directional MaxHerding lost to its own parent on both banks.

The only encouraging 1NN result on symmetric noise was MaxHerding on CIFAR-100 SimCLR. It gained 0.44 percentage points against its own parent, 0.17 against the shuffled-label version and lost 0.85 against the best of MaxHerding, full-pool U-Herding and ProbCover. Neither the other banks nor the ProbCover variant support a general improvement.

| Raw 1NN, symmetric 20–50% | Directional vs MaxHerding | Directional vs ProbCover |
|---|---:|---:|
| CIFAR-100 BYOL | 18/56, −0.25 pp | 2/56, −0.98 pp |
| CIFAR-100 SimCLR | 41/56, +0.44 pp | 7/56, −0.57 pp |
| ImageNet50 BYOL | 18/56, −0.56 pp | 14/56, −0.84 pp |

Entries give strict wins and mean paired percentage-point changes. The 1NN table uses all fourteen budgets from 100 to 1,400 labels. Each method uses its own parent’s exact first 100 images. The 56 nested budget and noise cells share a single seed and do not represent 56 independent trials.

The primary test uses the original 300-epoch classifier at 100, 400, 800 and 1,400 labels. [Native decisions](native_gate.csv) measure each rate against the strongest core method at that checkpoint. A pass requires three strict wins and at least +0.50 pp on average. A bank advances on clean or three of four symmetric rates. Incomplete rates stay pending. [Paired scores](paired.csv) and [regime averages](summary.csv) show both classifiers and separate CIFAR-100N. [Method and thresholds](PROTOCOL.md).

## Recovery

All 116 selection trajectories and 1,624 secondary scores were retained. The first native evaluator processes loaded the acquisition module named `selector` in place of the classifier’s own module. Restricting that import to selection fixed the collision. No weight, measured selection, noise vector, evaluator or training parameter changed. The replacement jobs first check a clean trajectory on each bank and run the remaining indices only after that succeeds.

| Bank | Orders | Original fit | First repaired fit | Remaining repaired fits |
|---|---:|---:|---:|---:|
| BYOL | 32913712 | 32913713 | 32915321 | 32915322 |
| SimCLR | 32913729 | 32913730 | 32915323 | 32915334 |
| ImageNet50 | 32913732 | 32913733 | 32915336 | 32915337 |

BYOL order-repair array 32914919 completed five missing trajectories. The dependent 32914920 fit tasks hit the same import failure. The guarded retry includes exactly those five tasks among the forty BYOL orders.

Run `bash matched_research/omega_search/directional_label_weight_20261212/refresh.sh` from the repository root to fetch scores for this experiment and the neighboring [learning-progress study](../local_learning_progress_20261212/RESULTS.md). It verifies start histories, ordered membership hashes, label-vector hashes, seed and test counts before regenerating the tables. The targets are 464 directional native scores and 232 progress native scores.
