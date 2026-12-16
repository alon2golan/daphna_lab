# How much should we normalize a selected center?

After [Equal source](MASS_BALANCE.md), the clean validation rank improved everywhere, but CIFAR-100 BYOL lost 0.75 points on test vs Immediate discount. A retrospective breakdown in mass_profile.csv found that test queries whose new nearest center has graph volume exceeding three class units account for 0.62 points of that loss. On ImageNet50 the same group accounts for 0.31 of a 0.41 gain. The diagnostic threshold is descriptive and does not enter the new formula. The source graph volumes averaged 4.84 on BYOL and 1.63 on ImageNet50.

Fix three changes to the same multiplier, one at a time. Same protocol, same shared-vote kernel and m_j=sum_s f_s q_sj. Only f_s changes. Write e_s=(C/N) sum_j q_sj for squared graph overlap q_sj. Immediate discount uses f=1. Equal source uses f=1/e_s.

1. Effective dimension (primary). Let rho=1/mean_s e_s and use f_s=1−rho+rho/e_s. If the graph really has C independent directions, trust the one-class normalization. Otherwise shrink it back toward the raw rule. To see why, put G=Z^T Z. Its eigenvalues lambda are nonnegative and sum to N since z rows are unit length. Then C rho=N²/tr(G²)=(sum lambda)²/sum lambda² is the participation ratio. It lies between 1 and C. The rule uses the same formula everywhere with no fitted coefficient.
2. Boost narrow. Use f_s=max(1,1/e_s). This removes only the discount for broad sources and preserves the increased count of narrow sources.
3. Reduce broad. Use f_s=min(1,1/e_s). This keeps only the broad-source reduction.

Freeze all 15 orders before measuring validation or test. Repeat all clean, synthetic and human-label gates and pairings of MASS_BALANCE.md, including the independent validation choice by worst bank and the trained classifier for that choice. The previous validation/test mismatch makes it especially important to include the entire test grid. No new noise draws or test-set selection.

## Results

Use **coverherding ablation → Support normalization → Original pools → Effective dimension**. Open **Accuracy vs. reference** for paired curves or **Scorecard** for wins. All gains below are average percentage points including ties and losses at 100, 200, …, 1,400 labels. A win means strictly higher accuracy than the highest of MaxHerding, both classifier-based U-Herding controls and the available fixed ProbCover settings at that budget. All use the same evaluation head and test targets. The upper chart is the MLP and the lower is cosine 1NN.

| Clean bank | ρ | Different images at 1,400 vs Immediate | 1NN vs strongest | 95% range | Validation vs strongest | 1NN vs Immediate | MLP vs strongest |
|---|---:|---:|---:|---:|---:|---:|---:|
| CIFAR-100 BYOL | .207 | 37 | 12/14 +0.521 | +0.167 to +0.802 | 14/14 +0.574 | −0.051 | 8/14 +0.038 |
| CIFAR-100 SimCLR | .539 | 111 | 13/14 +0.641 | +0.199 to +1.046 | 13/14 +0.599 | −0.026 | 9/14 +0.357 |
| ImageNet50 BYOL | .613 | 103 | 13/14 +0.851 | +0.120 to +1.420 | 14/14 +0.824 | +0.291 | 0/14 −1.280 |

Effective dimension won the validation screen. With 1NN it wins 38/42 (+0.671) on clean images. The 100–2,000 extension gives 55/60 (+0.653). Including Netta’s NPC in the 14-budget comparison gives 38/42 (+0.603). Letting ProbCover pick among seven radii at each budget gives 36/42 (+0.529). The extended comparison with other acquisition controls gives 33/42 (+0.312), with only +0.016 on CIFAR-100 BYOL. Barlow Twins (11/14, +0.406) and MoCo (11/14, +0.336) lack published U-Herding and fall short of the main criterion.

The clean 1NN gain over the identical kernel with a unit weight was +0.286 on average and −0.046 on ImageNet50. Against Immediate discount it was +0.071 overall, winning 21/42. Boost narrow won 35/42 (+0.608) and Reduce broad won 35/42 (+0.545) against the paper families. Effective dimension clears the original 1NN target but fails our stricter requirement to improve on Immediate discount everywhere. The full shared kernel explains much of the performance. See the [direct transfers](MASS_DIRECT.md) and [split pools](MASS_HALF.md). The clean MLP result was 17/42 (−0.295).

Symmetric 20–50% noise gives 63/168 (−0.244) with 1NN. Asymmetric 20–50% gives 90/168 (+0.066). Fixed human CIFAR-100N gives 17/28 (+0.112) with 1NN and 5/28 (−0.729) with MLP. These use the three primary banks, excluding ImageNet50 for human noise. Synthetic conditions share a single paired draw per bank and condition. No synthetic MLP result is inferred.

The 2,000 stratified test-image resamples preserve the entire trajectory of each image and choose the strongest control again inside each draw. They condition on the selected sets, same seed and fixed features. They do not cover training randomness or previous test-set exploration. Budgets share labeled images, so the wins are descriptive. The validation split helped choose the method. Neither it nor the previously inspected test set provides an independent confirmation of a state-of-the-art result.

## Reproducing

Use the same input banks, fixed labels, graph cache and thread settings as [Immediate discount](IMMEDIATE_RESULTS.md). Run from this directory with the research Python environment. Keep the archived reports and run in a separate checkout. The lock, validation and replay checks stop on mismatches.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for study in mass_balance mass_shrink; do
  for bank in byol simclr imagenet50 barlow moco; do python "$study.py" "$bank"; done
  for stage in lock valid test; do python "$study.py" "$stage"; done
  for bank in byol simclr imagenet50; do python "$study.py" fit "$bank"; done
  python "$study.py" mlp
  if [ "$study" = mass_balance ]; then python mass_profile.py; fi
done
python mass_intervals.py
```

Run the linked direct, halves and confidence studies before the combined regression check in test_mass.py. The tests compare the greedy orders with dense calculations, verify the source and target normalization identities, replay the original direct orders and check the split and label histories.
