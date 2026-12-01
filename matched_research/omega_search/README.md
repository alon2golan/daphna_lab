# Uncertainty and herding

## How to explain a candidate

1. Name the published reference, what it selects, and which classifier makes the prediction. If the immediate reference is a lab variant, name it and also report its published parent.
2. Start from zero labels. In plain language describe one baseline round in order: what is known, how candidates are scored, what gets purchased, how the model learns and when it is evaluated. Define each symbol or graph term on first use.
3. Repeat the same steps for the candidate using the same words and notation. Bold the one or two changed steps. Give the exact score and one small numerical example showing how the same target contributes to each method.
4. Report the paired accuracy difference in percentage points, wins out of matched budgets, and settings winning a strict majority of budgets. Keep native-classifier results and 1NN separate, and distinguish human labels, clean labels and synthetic noise. Include losses, incomplete pairs and number of seeds.
5. End with the exact Streamlit page and controls for the pseudocode, absolute accuracies and paired differences. Keep the chat summary short and put the full budget grid in the app.

The December 1 completion grid covers additive NPC, risk-only NPC, split-label broadcast JS and risk-only herding. The paired seed-zero grid contains ten annotation settings and twelve candidate/reference methods across the two families. Before submission, 83 of 120 trajectories had every classifier checkpoint from 400 to 2,000 in steps of 100. The 37 missing trajectories are covered by NPC jobs 32736118 and 32736127 and herding job 32736133. The one-time export job 32736140 verifies all 2,040 requested checkpoints including readout ranges, paired annotation fingerprints and the original acquisition-history checks. Its final tables are published on the lab cluster under `/cs/labs/daphna/tomn/projects/cifar100_grid_fill_20261201/verified_exports/`. For the local dashboard, `accuracy.csv` and `published.csv` belong in `results/`, and the three NPC score and history tables in `npc_risk/`. [Herding launch](grid_fill/README.md) · [NPC launch](npc_risk/PROTOCOL.md)

The primary question is whether changing the weight of a target image changes which labels are acquired and improves held-out classification. A separate diagnostic asks whether the score ranks prediction errors. A classifier can fail on an image for which buying another nearby annotation would have little value.

## Paired design

The full acquisition studies reuse the original seed-0 45,000-image CIFAR-100 BYOL pool. Herding uses the dense Gaussian coverage kernel. Broadcasts use the 13-neighbor propagation graph. Every herding and standalone arm starts with the same 100 purchases, buys one stored annotation per image and updates in batches of 100. The native readouts are the archived 300-epoch MLP and cosine 1NN on 10,000 clean test images. MLP checkpoint selection uses the same 5,000 clean validation images as its reference. Comparators include MaxHerding and the lab's fixed-bandwidth U-Herding implementation. Base neighbor JS and three-step broadcast JS are separate project comparators. Released NPC, Weighted NPC and ProbCover start empty and choose their own first 100, as documented in `published_controls/README.md`. Conditions cover clean, symmetric and superclass-cyclic asymmetric noise at 20%, 30%, 50%, and CIFAR-100N with its fixed human annotations. The synthetic replication of risk-only coverage also tests 40%.

Primary budgets are 400, 800, 1,200, 1,600 and 2,000. Budgets along a trajectory are correlated. Counts of winning budgets describe the observed grid. Independent replications change the pool or synthetic noise draw as indicated by each protocol.

| Comparison | Only component changed | Question |
|---|---|---|
| Broadcast JS vs percentile broadcast JS | Raw normalized JS becomes its within-pool percentile | Does the scale of the original weight matter? |
| Split-label vs original broadcast JS | Give each existing broadcast rule a disjoint, fixed half of each acquired batch | Does sensitivity to which annotations were seen create a useful committee? |
| Broadcast JS vs worst broadcast margin | Scalar score of the same two graph predictions | Does prediction ambiguity help select targets? |
| Worst vs mean broadcast margin | Worst margin across rules becomes the margin of their average prediction | Does model disagreement add to ordinary uncertainty? |
| MaxHerding vs bootstrap backup | Unit target weight becomes one plus the probability that dropping the nearest anchor changes the predicted label | Is unstable label coverage worth more? |
| Bootstrap vs single backup | All backup ranks become one backup neighbor | Does exact resampling add value? |
| Risk-only vs bootstrap backup | Drop the additive uniform term | Does directing all coverage toward unstable targets improve acquisition? |
| Local correction gain vs bootstrap | Subtract the estimated disagreement between two plausible replacement labels | Does modeling correctable error help? |
| Shared-nearest-label vs MaxHerding | Weight a target by the size of its nearest purchased image's territory | Does splitting overused labels improve accuracy? |
| All-anchor vs nearest-anchor kernel variance | Weight by the RBF residual variance given every purchased image or only the nearest | Does accounting for overlapping anchors help? |

## Reading the results

- `ranking/evaluate.py` evaluates uncertainty on unqueried images in the same frozen MaxHerding history for every score. It replays the saved reference MLP and checks its clean test accuracy. An absent MLP row means the archive lacked the checkpoint at the time of the replay.
- `ranking/aum_audit.py` compares released AUM with three graph scores for wrong purchased annotations. The input consists of the exact NPC acquisitions at each primary checkpoint. A seeded five-fold split hides each scored image's annotation from both graph broadcasts. We score raw JS, the negative margin of the acquired class under the mean prediction, and the worse margin between the two broadcast rules. The assigned class is read only at scoring time for those two margins. AUROC and average precision use clean training labels retrospectively. This evaluation measures error ranking. It does not change NPC's training or query order.
- `disagreement/forks_paired.csv` measures the effect of a single 100-label purchase starting from the same four MaxHerding histories. `results/direct.csv` instead measures successive purchases from each method's own history, using 1NN. Both use only annotations for queried images in making later decisions.
- `results/accuracy.csv` contains the native full-pipeline MLP and 1NN outputs available at export. `export.py` verifies the annotation-vector digest, first 100 images, eligible rows, and fitted model's ordered membership digest for every checkpoint. Missing rows have no imputed accuracy.
- `weights/README.md`, `gain/RESULTS.md`, `unit_risk/RESULTS.md` and `disagreement/PROTOCOL.md` document the exact score, raw measurements and matched ablations. The three 5,000-image pilots share fixed noise draws across the three subsets. Fresh-noise replications are marked separately.

The Streamlit page is **Uncertainty and herding**. Its **Pseudocode**, **Accuracy** and **Accuracy vs reference** views use these exports. Select **Error ranking** to see AUROC on the unqueried pool and the held-out nearest-neighbor diagnostic. Selecting an experiment or noise condition changes the rows being compared.

The native acquisition arrays run under Slurm jobs 32712685 (two broadcast margins), 32712741 (two backup weights), and 32712897/32712898 (percentile broadcast). The standalone sequential array is 32712920. Run the two exporters on the research cluster as follows.

The frozen archive reached the filesystem limit on hard links to its configuration. Native workers copy the identical common input files before calling the original snapshot builder. Array 32713179 resumes the five affected first batches. Stage `snapshot_io.py` alongside both workers and `disagreement/committee.py` alongside the standalone worker. The split-label standalone and full-pool acquisitions use jobs 32713261 and 32713267.

```sh
python export.py accuracy.csv
python export.py --direct direct.csv
```

The uncertainty literature includes committee disagreement and bagged nearest-neighbor class probabilities. The proposed contribution is how each score allocates coverage under the shared acquisition protocol. The original broadcast JS has an exact information interpretation for an equally weighted choice between the hard and soft broadcast rules. Claiming a general measure of epistemic uncertainty would require additional modeling assumptions. [Committee disagreement](https://aclanthology.org/D08-1112/) · [Bagged nearest neighbors](https://academic.oup.com/jrsssb/article-abstract/67/3/363/7109474) · [U-Herding](https://arxiv.org/abs/2412.20644)
