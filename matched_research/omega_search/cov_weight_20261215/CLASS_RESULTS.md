# Do class votes improve CovHerding?

Open [coverherding ablation](http://127.0.0.1:18510/coverherding-ablation) → **Shared votes + discount** → **Target agreement**. Choose **Within batch** for the most promising result, **Original kernels** to isolate changing only the weight on MaxHerding or ProbCover, or **Class votes**, **Volume correction** and **Nearest match** for the other tests. Each has learning curves and a scorecard. Use **Pseudocode** for the step-by-step [formula sheet](../../../vast_herding_dashboard_20261120/COVERHERDING_ABLATION.md).

## Decision

Keep the [immediate discount](IMMEDIATE_RESULTS.md) as the simpler clean 1NN candidate. The first-batch check is a promising ablation, with **38 of 42 strict wins, +0.66 points** against the strongest of the three requested references across the priority banks. Yet it adds just +0.06 points over immediate and +0.02 over the batch discount. The class check changed only one clean trajectory. There is no convincing noisy-data or general neural-classifier win.

Each cell below gives strict wins out of 14 and mean change in accuracy points. Budgets are 100, 200, …, 1,400. The first two columns compare to the best of MaxHerding, classifier-based U-Herding and fixed ProbCover at each budget. Include the published U-Herding 1NN trajectory where available on the three priority banks. MLP uses full-pool U-Herding. The NPC column adds AUM-filtered NPC under the same 1NN evaluation. The extended column also includes the six Fermat settings and, where available, TypiClust and purity-calibrated ProbCover. For each column we pick the strongest comparator at each budget and keep the proposed rule fixed.

| Clean data | 1NN, three refs | MLP, three refs | 1NN, add NPC | 1NN, extended | 1NN, vs. immediate |
|---|---:|---:|---:|---:|---:|
| CIFAR-100 BYOL | 12 +0.57 | 13 +0.53 | 12 +0.39 | 8 +0.07 | 0 +0.00 |
| CIFAR-100 SimCLR | 13 +0.67 | 12 +0.60 | 13 +0.65 | 11 +0.22 | 0 +0.00 |
| ImageNet50 BYOL | 13 +0.75 | 1 −0.69 | 13 +0.75 | 13 +0.63 | 7 +0.19 |
| CIFAR-100 Barlow Twins | 8 +0.26 | 4 −0.52 | 8 +0.24 | 7 −0.04 | 0 +0.00 |
| CIFAR-100 MoCo | 10 +0.24 | 6 +0.01 | 7 +0.12 | 4 −0.21 | 0 +0.00 |

The zero-gain rows are exact ties. Across the three priority banks the safeguard won 42/42 vs. MaxHerding (+3.22), 42/42 vs. full-pool U-Herding (+3.91), 42/42 vs. released U-Herding (+4.41) and 39/42 vs. the stronger fixed PC radius (+0.80). Against the best three including historical settings it achieved 56/60 (+0.61) through 2,000, with published U-Herding included only where verified. Taking the best PC radius separately per budget reduces 38/42 to 35/42 (+0.52). Adding matched three-ball coverage gives 38/42 (+0.60). The extended comparison gives 32/42 (+0.30). The remaining gains do not establish a field-wide state of the art.

## What changed

The [kernel](DIRECTION_RESULTS.md), radii and selector match the earlier [immediate rule](IMMEDIATE_RESULTS.md). Credits use three nested ProbCover balls, graph agreement and shared neighborhood votes. We compared each new weight against the same kernel and the same update schedule, then used separate comparisons against the original methods. For target j, let z be a unit vector from the training graph. A selected image i supplies (zᵢᵀ zⱼ)² support. Let m be the sum over completed batches, h the largest total for one observed class, and p the sum for images selected in the current batch whose labels have yet to arrive.

* **Immediate discount** uses 1/(1+m+p).
* **Leading class + pending images** uses 1/(1+h+p). Assigning every pending vote provisionally to the leading class is an upper bound on the eventual largest class total. Once the 100 labels arrive, replace provisional votes with their observed classes. This discourages duplicates in the same batch.
* **First-batch check** predicts each of the first 100 observed classes from the squared direction votes of the other 99. Use the second rule if more than 50 are correct and the first otherwise. Both produce exactly the same first batch. The cutoff was chosen after inspecting these training diagnostics and is exploratory.

The first batch recovered 25 labels on BYOL, 35 on SimCLR and 81 on ImageNet50. The number of classes differs between datasets. Under 20–50% noise the rule activated only on ImageNet50 asymmetric 30% (52 correct). It left the other 39 synthetic trajectories unchanged. Always using class votes gives 9/14 (+0.09) on clean BYOL, 14/14 (+0.67) on SimCLR and 13/14 (+0.75) on ImageNet50. On ImageNet50 the simple control that sets the weight to one after the first 100 is even stronger on 1NN, with 13/14 (+0.89). This control won only 2/14 (−0.58) with the ImageNet50 MLP. On BYOL this control falls to 4/14 (−0.11). The evidence points to the shared kernel and the way it distributes coverage as an important source of improvement.

## Noisy data

Each row compares the first-batch check to the strongest three references, 1NN, 100–1,400. The fixed human annotations are separate from the synthetic conditions. All CIFAR runs verified the clean vector against the full training bank before subsetting, used the same official human fine labels across methods, and evaluated against clean test labels.

| Condition | Three priority banks | All available banks |
|---|---:|---:|
| Clean | 38/42 +0.66 | 56/70 +0.50 |
| Symmetric 20–50% | 75/168 −0.25 | 141/280 −0.13 |
| Asymmetric 20–50% | 91/168 +0.03 | 147/280 −0.01 |
| CIFAR-100N | 18/28 +0.26 | 39/56 +0.28 |

## What failed

* [Class-weighted batch votes](CLASS_VOTES.md) used the largest class total, its lead over the second, or the disagreeing fraction. They scored 37, 24 and 31 wins out of 70 on clean 1NN (+0.11, −0.40 and −0.17). The first two improved symmetric noise by about 0.12 points over the scalar batch control but won only 135 and 138 of 280 against the three references. Their asymmetric results were negative.
* [Volume corrections](CLASS_VOLUME.md) returned close to the batch discount. The blend and cap gave +0.46 and +0.44 against the original references, compared with +0.49 for batch discount. [Nearest-match](NEAREST_MATCH.md) variants lost between 0.93 and 1.33 points.
* [Direct weights](DIRECT_VOTES.md) replayed all 2,000 selections of ordinary MaxHerding and tuned ProbCover with unit weights. For the three priority banks, changing only to leading-class weight cost 0.30, 0.57 and 0.28 points vs. MaxHerding. The same changes on ProbCover gave −0.09, +0.13 and −0.04.
* The retrospective audit found particularly homogeneous neighborhoods for images selected on ImageNet50. For budgets 300–1,400, on average 91.5% of the 13 nearest neighbors of the most recent batch belonged to the same class, compared with 66.0% for full-pool U-Herding. This is a diagnostic using hidden classes after selection. It cannot establish the cause of the neural deficit. The acquisition functions only receive already observed labels.

## Uncertainty and limits

With ordinary three-ball coverage added to the fixed controls, excluding the published U variant, mean paired 1NN changes and stratified 95% intervals were +0.53 [0.22, 0.82] on BYOL, +0.61 [0.28, 0.94] on SimCLR and +0.69 [0.03, 1.34] on ImageNet50. The ImageNet50 difference against immediate was +0.19 [−0.17, 0.53]. The 5,000 resamples preserve all 14 budgets for each test image and hold the comparator choices fixed. On the earlier validation split, corresponding changes against the fixed controls with coverage were +0.28, +0.37 and +0.43. Multiple methods, validation outcomes and test-informed radii have been inspected. The intervals exclude the effects of that search and of different training seeds. Treat these as paired exploratory results under seed 0.

## Reproduction

From this directory with the frozen inputs used in [the prior study](IMMEDIATE_RESULTS.md), use bank arguments byol, simclr, barlow, moco, imagenet50. Code and output histories contain no raw image banks. Each method sees the same annotation vector, including the pinned CIFAR-100N condition. All metrics in [the comparison export](class_comparison.csv) include ties and losses in the mean.

1. Run class_audit.py and class_predictability.py. Run class_votes.py on all banks, then lock and valid. Run class_volume.py on the banks, then lock and valid. Run class_votes_extra.py on the banks, then lock. Run class_vote_score.py with each of pilot, extra and volume followed by the banks, then report pilot extra volume.
2. Run nearest_match.py with the banks followed by lock, valid and test. Run direct_votes.py with the banks followed by lock and report. The Gaussian check requires the cached continuations described in DIRECTION_PARTS.md.
3. Run class_vote_cpu.py with the banks, then report. Each prefix is fit for 300 epochs using the same pinned local trainer and membership keys. The first identical prefix uses the verified saved fit.
4. Run pending_votes.py with the banks then lock. Run pending_score.py, pending_interval.py and pending_noise.py with the latter taking the banks then lock and report. Run pending_cpu.py imagenet50 for the changed prefixes, then pending_cpu.py report.
5. Run stop_discount.py on the banks followed by lock and score. Run stop_cpu.py separately with arguments 0, 1 and 2, then report. Run class_report.py and test_class_votes.py. The chart audit is test_target_panel.py in the dashboard directory.
