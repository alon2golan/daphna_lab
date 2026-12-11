# Cluster coverage in calibrated ProbCover

The existing 0.65 radius is shared across feature banks. ProbCover recommends choosing the radius from each embedding. Apply that rule to both arms here, and retain the fixed-radius result as an additional comparison. Use only the eligible training features throughout acquisition. [ProbCover, section 3.2](https://openreview.net/pdf?id=u6MpfQPx9ck#page=7)

1. Cluster normalized eligible features with k-means, using the known number of classes. Each training image gets a cluster index g(j). These pseudo-classes depend only on features. On the common radius grid choose the largest radius for which at least 95% of training images have only their own pseudo-class in their ball.
2. Start with no selected images. Write O for the currently uncovered images. For each cluster g, count how many of its images have already been covered by at least one selected ball. Call the count C_g. Include all previous choices within the current batch.
3. The calibrated ProbCover reference uses a weight of 1 for each uncovered target j. The candidate changes that weight to **ω_j = 1 / (1 + C_g(j))**. In both arms, select the image i maximizing the sum of weights over uncovered targets inside its ball. Retain the released selector's tie breaking.
4. Mark the targets in that ball covered immediately and repeat. Obtain labels for each batch of 100. Both arms fit the same native MLP and evaluate cosine 1NN on all labeled images using the same observed vector. The acquisitions themselves are label independent.

For example, suppose A covers eight new images in a cluster with 19 covered images. B covers three new images in a cluster with one covered image. ProbCover picks A, 8 versus 3. The candidate picks B, 0.4 versus 1.5. The weight is the derivative of log(1 + C_g), so an additional covered target carries more weight when its cluster has little previous coverage. The score is a first-order approximation to the change in summed log coverage. The cluster-balancing principle has precedents in subset selection and low-budget active learning. [Wei et al.](https://proceedings.mlr.press/v37/wei15.html) · [TypiClust](https://proceedings.mlr.press/v162/hacohen22a.html)

## Pilot fixed before evaluation

The second family member uses the same groups, calibrated balls, covered-cluster counts, weight and update schedule. In both members let q_j be the greatest similarity of target j to any previously selected center, initially zero. Select i maximizing Σ_j ω_j max(K_ij − q_j, 0). The radius member takes K_ij equal to the ball-membership indicator. The Gaussian member takes the archived full-pool MaxHerding K_ij = exp(−‖z_i−z_j‖²). In both arms the counts C_g always track covered radius-ball targets. The Gaussian member changes only ω with respect to unit-weight MaxHerding. Both members run on all three banks before any new accuracy is read.

Use CIFAR-100 BYOL, CIFAR-100 SimCLR and ImageNet50 BYOL. The primary conditions are clean and symmetric 20%, 30%, 40%, 50% with four checkpoints per condition at 100, 400, 800 and 1,400 labels. Asymmetric 40% and the fixed official CIFAR-100N labels provide secondary checks. The candidate and calibrated control use identical clusters, graph, pool, normalization, annotations and native classifier.

For each condition report the strict number of wins at the same budget against the best of calibrated ProbCover, fixed-radius ProbCover, MaxHerding and classifier-based U-Herding. Also report gain against the matched calibrated ProbCover control alone. Carry a bank/regime forward if the candidate wins at least 3/4 paired checkpoints with a mean gain of 0.50 percentage points or more over the best reference. For a symmetric-noise pilot require this at 3/4 noise rates at minimum and show all four individually. For a family-wide claim, compare every nominated member with every reference across the claimed banks and regimes. The members can exchange first place. Choosing a winning member separately in each cell gives only an optimistic diagnostic. A successful pilot still needs all 14 budgets and independent replication.

## Phoenix runs

The remote root is `/cs/labs/daphna/tomn/projects/covherding_balanced_coverage_20261211`. Each bank has immutable selection files under `orders/`. The native fit and export job IDs are in the evaluation job manifests.

| Bank | Calibrate geometry | Calibrated ProbCover and weighted radius orders | Weighted Gaussian order |
|---|---:|---:|---:|
| CIFAR-100 BYOL | 32907977 | 32908014 | 32908180 |
| CIFAR-100 SimCLR | 32907978 | 32908015 | 32908181 |
| ImageNet50 BYOL | 32907979 | 32908016 | 32908182 |

The additional Barlow confirmation calibrated its paper reference using CPU compute (geometry job 32908449, selector 32908450). The three main geometry jobs also support the same CPU distance calculation when a GPU is unavailable. Their job IDs and dependencies are retained. `snapshot.py` reads only completed native checkpoints, verifies ordered membership, annotations and clean test counts, and `import_pilot.py` pairs each available checkpoint with all three archived references. Missing arms are shown as pending in Streamlit.

| Feature bank | Calibrated radius | Pure balls at calibrated radius | Pure balls at 0.65 |
|---|---:|---:|---:|
| CIFAR-100 BYOL | 0.50 | 96.57% | 82.3% |
| CIFAR-100 SimCLR | 0.50 | 96.55% | 78.0% |
| ImageNet50 BYOL | 0.65 | 96.92% | 96.9% |
| CIFAR-100 Barlow Twins | 0.55 | 96.42% | 84.1% |

Purity is defined using k-means pseudo-classes on eligible training images. The full curves and input hashes are in the calibration directory. The ImageNet50 control reuses the original distance graph at its calibrated radius. All three primary banks have a separate cosine 1NN readout on the same selected sets (jobs 32908802, 32908803, and 32908804); only the primary native MLP determines pilot advancement.

All 240 secondary 1NN checkpoints completed. Across the four symmetric rates and four pilot budgets, simultaneous wins over all references were 0/16 on CIFAR-100 BYOL, 0/16 on CIFAR-100 SimCLR and 0/16 on ImageNet50. The weaker family member averaged −5.41, −2.78 and −4.81 accuracy points from the strongest reference respectively. The radius member individually won 2/16, 0/16 and 4/16. The Gaussian member won 0/16 on each bank. All 24 ImageNet50 calibrated reference checkpoints matched the original published-selector histories and archived cosine 1NN accuracies.

For label-independent selection and cosine 1NN, let A be clean accuracy as a fraction and let p be the marginal probability of a symmetric label flip to one of the other C−1 classes. The test image keeps its nearest center regardless of the noise draw. A correct center remains correct with probability 1−p. An incorrect center becomes correct with probability p/(C−1). Hence expected accuracy over noise draws equals (1−p)A+p(1−A)/(C−1). Subtracting two methods' expected accuracies scales their clean difference by 1−pC/(C−1), which is positive throughout the studied rates. This also holds when the dataset has an exactly fixed number of uniformly chosen flips.

On clean labels each candidate fell below the strongest label-independent reference (unit MaxHerding, fixed-radius or calibrated ProbCover) at all four pilot budgets on every primary bank. Therefore neither candidate beats that reference in *expected cosine 1NN accuracy* at any of the 48 symmetric rate–budget–bank cells. This deduction is specific to label-independent acquisition and 1NN. The native MLP and the label-adaptive bootstrap family require empirical replication.

### Completed native MLP pilot

All 240 native MLP checkpoints passed the membership and annotation checks. Across 100, 400, 800 and 1,400 labels at each of the four symmetric noise rates, the joint family won **0/48** comparisons. Each entry below compares to the strongest of MaxHerding, classifier U-Herding, fixed-radius and calibrated ProbCover at that same budget.

| Dataset and features | Balanced radius | Balanced Gaussian | Both simultaneously |
|---|---:|---:|---:|
| CIFAR-100 BYOL | 1/16, −3.77 pp | 0/16, −3.41 pp | 0/16, −4.52 pp |
| CIFAR-100 SimCLR | 0/16, −3.36 pp | 0/16, −3.30 pp | 0/16, −4.06 pp |
| ImageNet50 BYOL | 1/16, −4.26 pp | 0/16, −3.35 pp | 0/16, −5.59 pp |

On clean labels both individual members also lost at all 12 bank–budget pairs. The balancing weight failed the prespecified criterion for expansion.
