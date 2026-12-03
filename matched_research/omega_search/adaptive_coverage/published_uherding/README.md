# Released U-Herding on the BYOL bank

This contextual baseline runs the original U-Herding selector by Bae, Sutherland and Oliveira at commit 75299cd2acaba2a47d5f5218f2b55c28f308aaf7. It uses the release's true cold start, candidate subsampling, adaptive Gaussian kernel bandwidth and temperature-scaled margin. The controlled fixed-kernel comparison in this study uses the lab's fixed-bandwidth U implementation. [Authors' repository](https://github.com/BorealisAI/uherding/tree/75299cd2acaba2a47d5f5218f2b55c28f308aaf7) · [U-Herding paper](https://openreview.net/forum?id=UgPoHhYQ2U)

1. Start with zero labels. The authors' constructor draws a candidate subset using their compute_cand_size function and a seed-zero NumPy permutation; the bound is 35,000 candidates. Both candidate and target calculations in that round use the sampled pool plus earlier purchases. We isolate the seed-zero candidate RNG from native classifier fitting, which independently resets its RNG. Every condition uses the same released cold batch, budget 100 and initial bandwidth 1.0.
2. From the next round onward, fit the lab's original acquisition MLP on its usual split of purchased observations and use the original held-out calibration choice of temperature. Feed unit-normalized BYOL vectors to this trained MLP. When supplied dummy labels by the release’s dataloader, the wrapper simply returns the native MLP logits. The unmodified released code applies softmax with the chosen temperature and computes one minus the top-two probability gap. It zeros the scores of previously purchased items. Compare these emitted GPU uncertainty values against the native probe’s independently computed margins.
3. The released constructor sets its new bandwidth to the smallest positive pairwise distance between previously purchased BYOL feature vectors. It constructs the RBF kernel exp(−||z_i−z_j||²/h²) on its relevant indices. The unmodified released select_samples greedily chooses the next 100 images with its original tensor operations, tie order and uncertainty-weighted coverage update.
4. Query each selected annotation once. Refit the original 300-epoch native evaluation MLP on all purchased labels, and evaluate cosine 1NN on the same history. Both use clean test examples and the original held-out validation and training pools. Score every 100 labels through 2,000 on the same ten annotation conditions, including separately reported official aligned CIFAR-100N.

The labels, split, classifier, seed and frozen features are matched to the weight-only experiments; the candidate cap, kernel schedule, and first acquisitions differ. This is a direct use of the published acquisition implementation on the shared BYOL representation with the lab training/calibration protocol. It is not an end-to-end replication of the paper's complete training setup.

The research adapter imports the selector unchanged with the pinned candidate-size function and supplies BYOL as the external feature-loading dependency. The release files are not vendored in this tree. On the research cluster the privately staged source and its original license are under /cs/labs/daphna/tomn/projects/cifar100_published_uherding_byol_20261203/authors. The run script checks both upstream source hashes and license hash before use. To reproduce, stage this directory's run.py and run.sh alongside ../../snapshot_io.py, stage the pinned authors' uherding.py, io.py and LICENSE into authors/, run bash run.sh prepare, then bash run.sh INDEX for indices 0–9 on GPU. Run bash run.sh collect for the audited aggregate. Slurm prepared the plan in 32754672. The initial 32 GB GPU reservation 32754682 was never started because the account has no allocation on that GPU tier. Array 32755394 submits the same ten tasks to accessible 24 GB A5000 GPUs with 48 GB of host RAM. The first five completed on drape nodes. After the other five failed before producing a log on binky-05, array 32756532 resumed exactly those five tasks on the same A5000 model. The final export in 32757132 verifies the saved observed labels and membership at every budget. Each exported checkpoint includes model accuracy, cosine 1NN, annotation/membership fingerprints, actual bandwidth, calibration temperature and candidate count.

## Paired results

The final export contains all 200 planned checkpoints. The table uses all 170 condition–budget pairs from 400 to 2,000, each compared against released U-Herding on the same annotation draw, seed and evaluation head. Values give mean gain in percentage points, followed by strict wins / ties out of 170. Each cumulative budget shares purchases with earlier budgets.

| Comparison against released U-Herding | Native MLP | Cosine 1NN |
|---|---:|---:|
| Uncovered support | +1.638 (149 / 2) | +1.616 (156 / 0) |
| Uncovered support with outer 1+u | +1.683 (143 / 1) | +1.931 (160 / 0) |
| Square-root radius count | +0.808 (97 / 1) | +1.058 (149 / 0) |
| Plain MaxHerding | +0.377 (93 / 0) | +0.510 (121 / 2) |
| Lab fixed-bandwidth U | +0.809 (118 / 1) | +0.509 (120 / 0) |
| Original 1+u | +0.755 (111 / 1) | +0.973 (135 / 0) |
| Base JS | +0.391 (98 / 0) | +0.431 (119 / 0) |
| Plain ProbCover | +1.984 (157 / 0) | +4.518 (170 / 0) |

On the MLP, uncovered support wins a majority of the budgets in nine of ten settings. Its mean is −0.34 points at symmetric 20%. The outer 1+u version wins a majority in all ten, with means of +0.09 at symmetric 20%, +2.05 on CIFAR-100N and +5.07 at symmetric 50%. Plain ProbCover also beats this released U comparator in all ten settings, so winning this comparison alone does not establish a best method. All primary values use the original seed-zero annotation panel.
