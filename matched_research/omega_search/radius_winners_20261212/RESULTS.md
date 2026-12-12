# Does the target weight help after choosing a better plain radius?

This is an exploratory test-set comparison. The [plain radius scan](../radius_screen_20261212/RESULTS.md) chose a single radius per bank using clean 1NN. All three methods then use that same radius, with no tuning of the new weights.

## Paired cosine 1NN

The first 100 labels are identical within each bank. Entries show strict wins at 100 through 1,400 labels, followed by mean accuracy gain in percentage points over **plain ProbCover at the same radius**. Each synthetic family contains 14 budgets at each of 20%, 30%, 40% and 50% noise. Human labels have their own column. All 1,218 measured checkpoints record their own labeled memberships and share the same annotation vector within each bank and condition.

| Bank and radius | Target weight | Clean | Symmetric | Asymmetric | CIFAR-100N |
|---|---|---:|---:|---:|---:|
| CIFAR-100 BYOL 0.60 | Shared | 0/14, −0.55 | 2/56, −1.25 | 6/56, −0.46 | 0/14, −0.86 |
| CIFAR-100 BYOL 0.60 | Delegated | 0/14, −3.39 | 0/56, −2.34 | 0/56, −2.67 | 0/14, −2.28 |
| CIFAR-100 SimCLR 0.65 | Shared | 8/14, +0.37 | 21/56, −0.004 | 24/56, +0.16 | 4/14, −0.05 |
| CIFAR-100 SimCLR 0.65 | Delegated | 2/14, −1.15 | 8/56, −0.94 | 12/56, −0.63 | 2/14, −0.83 |
| ImageNet50 BYOL 0.85 | Shared | 2/14, −0.47 | 37/56, +0.63 | 41/56, +0.78 | — |
| ImageNet50 BYOL 0.85 | Delegated | 5/14, −0.11 | 22/56, −0.09 | 26/56, +0.04 | — |

ImageNet50 shared voting improves the observed noisy results. The expected advantage over repeated uniform symmetric draws is negative. For any two fixed, annotation-independent orders and 1NN, a correct nearest label stays correct with probability 1−η. An incorrect one becomes correct with probability η/(C−1). Thus E[Δη] = (1−ηC/(C−1))Δclean, giving an expected gap of about −0.30 pp averaged over the four rates for this pair. This identity does not apply to the trained MLP.

**Numerical check.** The table uses the Phoenix scorer throughout. The local Mac replay matched all plain scores. The weighted runs differ on one test image for delegated BYOL and one for shared ImageNet50. Each discrepancy picks between the two nearest labeled examples, separated by at most 0.00000114 in cosine similarity when recomputed in double precision. Every other test image agrees. The maximum checkpoint deviations are 0.01 pp and 0.04 pp respectively. [Predictions that differ](near_ties.csv)

## Original MLP

The MLP comparisons use 100, 400, 800 and 1,400 labels. The fully available SimCLR clean results are 3/4 wins (+0.62 pp, one tie) for shared voting and 0/4 (−0.86 pp, one tie) for delegated voting vs plain ProbCover. [Each condition and observed checkpoint count](conditions.csv) · [Per-regime summaries](regimes.csv) · [Paired deltas](paired.csv) · [Measured scores](accuracy.csv)

For the plain classifier on clean labels, changing the ImageNet50 radius from 0.65 to 0.85 won all four MLP comparisons (+9.40 pp). The same tuned order trailed the strongest of historical ProbCover, MaxHerding and classifier U-Herding by 1.17 pp, with a win at 100 labels only. On BYOL, 0.60 vs 0.65 won two of four MLP comparisons (−0.46 pp). SimCLR kept the historical radius.

The full grid requires 348 MLP checkpoints at the four screening budgets. Each complete clean or human comparison contains four paired checkpoints. A complete synthetic family contains 16. SimCLR retains all available historical MLP measurements in its native files, including additional budgets. Only four enter each screening comparison.

## Reproduction

Run `acquire_winners.py simclr byol imagenet50` in the local environment used for the radius screen. The pinned released weighted counting loop reproduced the entire BYOL and ImageNet50 plain orders, took all 4,200 selections per bank without fallback and used identical first batches across weights. SimCLR reuses archived orders after verifying their row hashes.

Phoenix jobs 32915880 and 32915882 prepare and verify BYOL and ImageNet50. Jobs 32915881 and 32915883 respectively contain 30 and 27 dependent classifier tasks. SimCLR uses the original raw and shared histories plus delegated array 32915743. Each new array iterates conditions with clean first and CIFAR-100N next on CIFAR. Within a condition the order is plain, shared and delegated. Run `bash sync.sh` locally to gather scores from both sources. The local report checks 1NN replays, test counts, labeled membership keys and annotation hashes before including any MLP result.

The separate dashboard extensions 32916030 and 32916043 add ten budgets to each plain BYOL and ImageNet50 trajectory. These use the same saved order and native CSV as their corresponding screening task. They enter the all-budget dashboard but are excluded from the four-budget comparisons above.
