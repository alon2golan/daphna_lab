# Feature votes with discount

Open [coverherding ablation](http://127.0.0.1:18510/coverherding-ablation) → **Vote uncertainty** → **Feature votes**. The **Scorecard** includes each bank, all four symmetric rates and paired 1NN intervals. In **Accuracy vs. reference**, leave **Batch discount** selected to isolate the effect of multiplying it by uncertainty. Use **Original kernels** to test the proposed weight by itself on ordinary MaxHerding or ProbCover. The [formula sheet](../../../vast_herding_dashboard_20261120/COVERHERDING_ABLATION.md) includes a worked example.

## What appears promising

On the three priority banks the combined rule improves **MLP** against the previous batch discount at 32/42 clean checkpoints (+0.62 accuracy points). The gain comes at a modest 1NN cost against that same parent, 17/42 wins and −0.07 points. This is the central ablation. Kernel and timing are identical. The simpler immediate discount is still a strong option when only 1NN matters.

The combined rule beats each original method at most clean budgets. Against the strongest method at each budget, performance is mixed. SimCLR is the strongest result, with 13/14 wins on 1NN (+0.84) and 12/14 on the MLP (+0.83). On ImageNet50 the neural deficit vs. the originals shrinks from −1.16 points for immediate discount to −0.03 for the combined rule. It is still only 7/14. On CIFAR-100 BYOL the weakness is 1NN, 8/14. We do not have a dependable win on all banks, both heads and synthetic noise.

These clean comparisons pool CIFAR-100 BYOL, CIFAR-100 SimCLR and ImageNet50 BYOL. The reference in each row uses the same evaluation head. Fixed PC uses radii 0.600, 0.650 and 0.825, respectively. For the strongest comparison we also include the historical ProbCover settings, plus released U-Herding for 1NN where available.

| Reference | Cosine 1NN | MLP |
|---|---:|---:|
| MaxHerding | 42/42 +3.13 | 42/42 +1.99 |
| Classifier-based full-pool U-Herding | 42/42 +3.83 | 37/42 +1.64 |
| Fixed PC | 37/42 +0.72 | 36/42 +0.93 |
| Strongest three | 34/42 +0.58 | 30/42 +0.47 |
| Previous batch discount | 17/42 −0.07 | 32/42 +0.62 |
| Previous immediate discount | 21/42 −0.02 | 32/42 +0.48 |

Adding NPC with its AUM filtering under the 1NN head to the strongest three gives 34/42 wins (+0.51). The wider set with the Fermat controls, calibrated ProbCover and TypiClust where available gives 32/42 (+0.22). The main 1NN interval excludes zero only on SimCLR among the five banks. These 5,000 stratified resamples preserve all budgets per test image, use full-pool U-Herding, and hold the reference choices fixed. See [intervals](evidence_intervals.csv).

## The rule

Use the [previous three-radius kernel](IMMEDIATE_RESULTS.md) with shared votes and the batch discount a = 1/(1+m), where m is the summed squared graph-direction overlap with already labeled images. For target j, each labeled image casts its squared positive cosine in centered unit feature space for its observed class. Find the two leading classes, the margin d between their totals and the sum v of the **squared individual votes** for those two classes. Multiply a by u = v/(v+d²), with u=1 if v=0. Hold the weight for the next 100 choices. Always update coverage after each choice.

For independent random multipliers with mean one and variance one, the perturbed gap has mean d and variance v. Cantelli's inequality gives u as an upper bound on the probability that this particular lead disappears. The true error rate can differ. A single dominant voter has less effective support than several equally strong voters. See the [initial rationale](EVIDENCE.md), [combination test](EVIDENCE_BLEND.md) and references there. Uncertainty weighting, effective sample size and moment bounds have prior art. The empirical contribution under study is this training-example vote bound as an acquisition weight.

The direct weight on the original selectors was inconsistent. Relative to those selectors, most of the cross-bank result depends on the shared kernel as well. The unchanged-kernel batch discount is the control for attributing a difference to u. The three-ball comparison against a paper method changes both credit and weight.

## Results and failed alternatives

<!-- measured -->

Strict wins / paired budgets and mean accuracy change in percentage points. Every mean includes losses and ties. A dash indicates an unmeasured comparison.

### Clean feature votes with discount

| Bank | 1NN vs. three | MLP vs. three | 1NN vs. batch | MLP vs. batch | 1NN vs. extended |
| --- | ---: | ---: | ---: | ---: | ---: |
| CIFAR-100 BYOL | 8/14 +0.28 | 11/14 +0.61 | 3/14 −0.22 | 8/14 +0.26 | 7/14 −0.23 |
| CIFAR-100 SimCLR | 13/14 +0.84 | 12/14 +0.83 | 9/14 +0.19 | 11/14 +0.35 | 12/14 +0.40 |
| ImageNet50 BYOL | 13/14 +0.60 | 7/14 −0.03 | 5/14 −0.18 | 13/14 +1.25 | 13/14 +0.48 |
| CIFAR-100 Barlow Twins | 5/14 −0.07 | 4/14 −0.26 | 2/14 −0.31 | 12/14 +0.47 | 4/14 −0.37 |
| CIFAR-100 MoCo | 12/14 +0.33 | 7/14 +0.25 | 9/14 +0.08 | 10/14 +0.42 | 7/14 −0.12 |

### All clean pilot weights, 1NN vs. three

| Weight | BYOL | SimCLR | ImageNet50 | Barlow Twins | MoCo |
| --- | ---: | ---: | ---: | ---: | ---: |
| Count variance | 2/14 −1.11 | 7/14 +0.34 | 6/14 +0.25 | — | — |
| Effective graph votes | 2/14 −1.19 | 7/14 +0.26 | 6/14 +0.10 | — | — |
| Feature votes | 3/14 −0.81 | 12/14 +0.51 | 12/14 +0.85 | 3/14 −0.74 | 6/14 +0.15 |
| Ridge votes | 3/14 −0.97 | 10/14 +0.42 | 12/14 +0.73 | — | — |
| Feature votes with discount | 8/14 +0.28 | 13/14 +0.84 | 13/14 +0.60 | 5/14 −0.07 | 12/14 +0.33 |
| Bounded boost | 10/14 +0.35 | 13/14 +0.64 | 13/14 +0.79 | — | — |
| Added evidence | 9/14 +0.33 | 13/14 +0.59 | 13/14 +0.88 | — | — |

### Symmetric noise, feature votes with discount vs. three

| Bank | 1NN 20% | 1NN 30% | 1NN 40% | 1NN 50% | MLP 20% | MLP 50% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CIFAR-100 BYOL | 0/14 −0.67 | 10/14 +0.26 | 1/14 −0.97 | 1/14 −0.66 | 1/3 −0.54 | 3/3 +1.91 |
| CIFAR-100 SimCLR | 14/14 +0.99 | 9/14 +0.79 | 13/14 +0.77 | 5/14 −0.47 | 3/3 +0.68 | 1/3 −1.03 |
| ImageNet50 BYOL | 6/14 −0.34 | 12/14 +1.48 | 8/14 +0.72 | 13/14 +1.98 | 0/3 −0.93 | 1/3 +1.41 |
| CIFAR-100 Barlow Twins | 7/14 +0.10 | 5/14 −0.20 | 12/14 +0.49 | 9/14 +0.28 | — | — |
| CIFAR-100 MoCo | 11/14 +0.41 | 13/14 +1.60 | 12/14 +0.90 | 10/14 +0.54 | — | — |

The MLP screen has only three budgets at each endpoint rate. Read the 20% and 50% figures separately.

### Other labels, feature votes with discount vs. three

| Bank | Asymmetric 20–50%, 1NN | CIFAR-100N, 1NN | CIFAR-100N, MLP |
| --- | ---: | ---: | ---: |
| CIFAR-100 BYOL | 29/56 −0.28 | 12/14 +0.50 | 10/14 +0.29 |
| CIFAR-100 SimCLR | 43/56 +0.53 | 13/14 +0.92 | 7/14 +0.46 |
| ImageNet50 BYOL | 36/56 +0.58 | — | — |
| CIFAR-100 Barlow Twins | 30/56 −0.07 | 8/14 −0.17 | 2/14 −0.54 |
| CIFAR-100 MoCo | 41/56 +0.57 | 12/14 +0.92 | 12/14 +1.09 |

### Clean direct transfers, 1NN vs. each original selector

| Bank | Feature votes on MaxHerding | With discount on MaxHerding | Feature votes on PC | With discount on PC |
| --- | ---: | ---: | ---: | ---: |
| CIFAR-100 BYOL | 1/14 −0.45 | 8/14 +0.09 | 2/14 −0.99 | 0/14 −0.65 |
| CIFAR-100 SimCLR | 6/14 +0.03 | 10/14 +0.27 | 3/14 −0.21 | 3/14 −0.07 |
| ImageNet50 BYOL | 2/14 −0.66 | 3/14 −0.49 | 5/14 −0.35 | 3/14 −0.45 |
| CIFAR-100 Barlow Twins | — | — | 4/14 −0.13 | 11/14 +0.44 |
| CIFAR-100 MoCo | — | — | 4/14 −0.51 | 4/14 −0.43 |

<!-- end measured -->

## Limits and reproduction

Across the priority banks the 1NN product wins 92/168 symmetric checkpoints (+0.32), 108/168 asymmetric (+0.28), and 25/28 on fixed human CIFAR-100N (+0.71). The original synthetic comparisons use a single shared vector per rate, seed 0. Many nested budgets share images. Means across budgets are descriptive. The first-batch selections and all labels are identical between the weight arms at 100 and change thereafter. Synthetic 30% and 40% lack the MLP comparison. No missing results are imputed. The neural screens at 20% and 50% compare to fixed ProbCover, MaxHerding and full-pool U-Herding at all three recorded budgets. Classification remains unchanged, and every selected label is used.

All CIFAR selections use the aligned full-bank 50,000-image check in the original input loaders, the official fixed human labels as an independent paired condition and the clean test labels. Selection only receives annotations for batches that are already complete. The validation split was used for shortlisting. The overall method search and radius choices have used these test sets before, and individual effects remain exploratory. Field-wide priority and an independent state-of-the-art result remain open.

To reproduce from this directory, use the same pinned features and greedy caches as the [previous study](CLASS_RESULTS.md). Primary banks are byol, simclr and imagenet50. The additional banks are barlow and moco. Each selection module takes bank arguments followed by lock. Numeric rows, order digests and integer selection paths are archived.

1. Run evidence.py on the primary banks and lock. Run evidence_valid.py on those banks and report. The pilot weights were shortlisted by validation before testing. Run evidence_follow.py on all five banks and lock.
2. Run evidence_blend.py on the primary banks and lock. Then run it with valid_byol valid_simclr valid_imagenet50 report. Run evidence_valid.py combine. Run evidence_transfer.py on all banks and lock. Run evidence_score.py with pilot extend extra blend hold noisy. The [validation export](evidence_validation.csv) also records the rejected alternatives.
3. For transfers, run evidence_direct.py and evidence_transfer_checks.py separately with all five banks followed by lock score. Only the three priority banks have exact Gaussian continuation caches.
4. For the 300-epoch heads, run evidence_cpu.py and evidence_second_cpu.py with each primary bank separately, then report separately. Run evidence_transfer_checks.py with fit_barlow fit_moco report. For the noisy checks, run evidence_noise_cpu.py with all primary banks then report. Run evidence_product_noise.py once per primary bank followed by report.
5. Run evidence_interval.py, evidence_score.py report and evidence_results.py. Verify with test_evidence.py and the dashboard's test_evidence_panel.py. The [summary export](evidence_summary.csv) contains the paired counts for each metric, reference, rate and available horizon.
