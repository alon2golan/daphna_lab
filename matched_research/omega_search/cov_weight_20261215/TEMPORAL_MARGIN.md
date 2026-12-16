# Two consecutive margins

## Why

On the clean Calibrated margin selections, the classifier was frequently wrong about images where its predicted class had changed between the last two batches. This uses the next observed labels in the existing acquisition log. For each of the 12 batches ending at 300 through 1,400, compare the two predictions *before* those labels were available. Classifier errors among examples that switched vs stayed were 73.8% vs 19.8% on BYOL, 76.1% vs 30.8% on SimCLR and 75.8% vs 14.4% on ImageNet50. The data concern selected images only. A hard example may still be a bad choice to label.

[Huang et al. (ICCV 2021)](https://openaccess.thecvf.com/content/ICCV2021/papers/Huang_Semi-Supervised_Active_Learning_With_Temporal_Output_Discrepancy_ICCV_2021_paper.pdf#page=4) use distances between model outputs on consecutive cycles for active learning. [U-Herding](https://arxiv.org/pdf/2412.20644#page=4) weights target coverage by uncertainty. We ask whether a change in class can be captured directly in the top-two margin without retraining extra models. No novelty or priority is assumed.

## One change

Start from the [Calibrated margin](CONSENSUS.md) parent. Use the same classifier trained on 80% and temperature-calibrated on 20% of labeled images. At each new batch store just the leader class a and its probability gap g=p1−p2 on each training target, where u=1−g. Use unmodified coverage for the first 100 (with immediate overlap discount), ordinary calibrated margins for 101–200, then compare two choices. The two schemes must replay the parent's first 200 images. The kernel, support, classifier, annotation usage, initialization and tie breaks never change. Keep all labels.

* Mean uncertainty. Replace u by (u_old+u_new)/2.
* Two-round margin (primary). Add the smaller of the two gaps to that mean if the predicted class changed. If the two leaders agree, this is exactly the first rule.

For each round t put q_t=(1−g_t)1/C + g_t e_(a_t). This is the most uniform distribution with the specified winner and gap. Indeed every valid vector's top entry must be at least (1+(C−1)g_t)/C. Setting the other entries equal achieves that minimum and maximizes entropy. Averaging q_old and q_new puts the same uniform background on each class. If the winners agree, the gap equals (g_old+g_new)/2. If they disagree, the gap equals |g_old−g_new|/2. The proposed uncertainty is one minus this gap. The equivalent two-scalar formula avoids storing class distributions. It lies in [0,1]. Only the target multiplier changes. No extra classifier is fitted.

## Protocol

Lock all ten order digests before scoring. Use the three primary clean banks and the official fixed human labels on both CIFAR banks after full-vector validation. Use the original clean test labels. Follow the immediate graph support and same three radii, classifier heads, seed, 100-label batches, 1NN through 2,000 and CPU MLP through 1,400 from ENDPOINT.md. Keep all 14 early checkpoints including the two identical to the parent. Compare against the strongest of both U-Herding controls, MaxHerding and all fixed ProbCover controls, and separately vs NPC where available. Seek 12 strict wins and +0.50 points per bank with the same rule and evaluator. Also compare the target correction with both its parent and the mean control. If both human results meet that criterion for the same evaluator, run the symmetric noise endpoints. These are exploratory tests, and tuning a different method to each bank or budget is excluded.

## Reproduction

The acquisition cache is the same one populated by the [parent and center-vs-target experiments](ENDPOINT.md). For the diagnostic, the predictions for the next batch were made before revealing that batch's labels. On the human condition a mistake refers to a disagreement with the fixed human annotation. The diagnostic is separate from test evaluation. The compressed rule can be calculated without storing the class-probability matrices. All experiments use a single seed and previously explored splits.

```sh
set -e
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python temporal_profile.py
for bank in byol simclr imagenet50; do
    python temporal.py "$bank" clean
    if [ "$bank" != imagenet50 ]; then python temporal.py "$bank" cifar100n; fi
done
python temporal.py lock
python scarce_score.py temporal score
for bank in byol simclr imagenet50; do
    for m in mean_unc two_round; do python scarce_score.py temporal "$bank" "$m" 0 1; done
done
python scarce_score.py temporal mlp
python test_temporal.py
```

Generating the orders separately by rule on ImageNet50 is equivalent. The runs use distinct outputs and the calibration cache checks both the labeled image IDs and the observed labels. The two common batches must also match the parent in MLP and 1NN. Ties are included in the count of budgets and contribute zero to the win count.

### Label access

The acquisition classifier fits and calibrates only with already observed labels. The separate evaluation MLP uses all acquired labels for fitting, and selects its checkpoint on the lab's held-out clean validation split under the same protocol for every arm. Those validation labels do not influence the selection of training images. Both evaluators use the original clean test targets. These results are conditional on the fixed split, features and one seed. Repeated observations of the same test set make the study exploratory.

## Symmetric noise protocol

Two-round margin qualified under 1NN on the two CIFAR-100N banks. Freeze this rule alone and check 20% and 50% symmetric noise on all three banks, using exactly the six draws, controls and matching rules in [the center comparison](ENDPOINT.md). Require identical first 200 selections to Calibrated margin, including temperature and membership at each of those checkpoints. Keep the human condition alongside using verified prefix digests. Use 100 through 1,400 by 100 for 1NN, and 400, 800 and 1,400 for the MLP. Advance if either evaluator beats the strongest of the three reference families by at least 0.50 points on average, with at least 12/14 or 2/3 wins, respectively, and beats its parent on average in every setting. Include a separate check against NPC for 1NN.

## Results

| Condition and features | Two-round margin, 1NN | Two-round margin, MLP | Mean uncertainty, 1NN | Mean uncertainty, MLP |
|---|---:|---:|---:|---:|
| Clean CIFAR-100 BYOL | 6/14 −0.103 | 9/14 +0.194 | 4/14 −0.251 | 7/14 +0.060 |
| Clean CIFAR-100 SimCLR | 14/14 +0.719 | 12/14 +0.954 | 14/14 +0.746 | 12/14 +0.909 |
| Clean ImageNet50 BYOL | 6/14 +0.149 | 5/14 −0.254 | 6/14 +0.114 | 5/14 −0.291 |
| CIFAR-100N BYOL | 13/14 +0.663 | 5/14 −0.328 | 11/14 +0.429 | 3/14 −0.467 |
| CIFAR-100N SimCLR | 12/14 +0.614 | 6/14 +0.121 | 11/14 +0.406 | 5/14 −0.099 |

Each entry gives strict wins over the strongest of the three reference families per budget and the average difference in percentage points. For clean data, the proposed rule wins 26/42 under each head (+0.255 with 1NN, +0.298 with MLP). The increment over Mean uncertainty was just +0.051 and +0.072. Relative to the matched Calibrated margin it was +0.030 (15/42) and +0.089 (23/42). Adding NPC to the strongest three on 1NN leaves 25/42 (+0.187). The gains do not generalize across the clean banks.

With human annotations the 1NN result was 25/28 (+0.638). Including NPC reduced that to 3/28 (−3.869). Relative to Calibrated margin the gain was +0.159 (16/28), and relative to Mean uncertainty +0.220 (18/28). Under the MLP the proposed rule won only 11/28 (−0.104) vs the strongest three. Open [coverherding ablation](http://127.0.0.1:18510/coverherding-ablation) → **Uncertainty weights → Two consecutive rounds → Scorecard**. The clean acquisition order list and its human counterpart were locked together before scoring with SHA-256 d7da0fef2366cf18c53ca3562d0206890ac673fdbb7a56b3df3578bbe4e3b528. All first 200 selections matched the parent and both heads matched its scores at these two checkpoints.

### Symmetric transfer

The order checks passed on all six new settings. These numbers use 14 common 1NN checkpoints, three MLP checkpoints, and their corresponding best reference per budget. The two fixed human controls were verified separately. The archive and replay of published U differ on ImageNet50 at 50% starting at 800. Both are in the 1NN comparison. Only the replay has matched CPU MLP measurements.

| Bank | 1NN at 20% | 1NN at 50% | MLP at 20% | MLP at 50% |
|---|---:|---:|---:|---:|
| CIFAR-100 BYOL | 8/14 −0.082 | 2/14 −0.492 | 1/3 −0.350 | 2/3 +0.480 |
| CIFAR-100 SimCLR | 13/14 +0.806 | 0/14 −1.129 | 2/3 +0.647 | 0/3 −1.703 |
| ImageNet50 BYOL | 6/14 −0.237 | 12/14 +0.589 | 0/3 −1.080 | 1/3 −0.493 |

Two-round margin wins 82/84 1NN checkpoints against MaxHerding (+2.980), but 41/84 (−0.091) against the strongest of the three, 19/84 (−0.155) against the parent, and 17/84 (−6.614) including NPC. Its MLP wins 17/18 (+1.797) against MaxHerding, 6/18 (−0.417) against the strongest three and 11/18 (+0.069) against the matched parent. The label change signal did not transfer. Do not expand to the wider synthetic grid.

Select **Uncertainty weights → Symmetric 20% or 50% → Scorecard**. For reproduction, after fitting the clean and human runs above use the same environment and the frozen controls from [the paired noise experiments](SCARCE_NOISE.md).

```sh
for bank in byol simclr imagenet50; do
    for c in sym20 sym50; do python endpoint_noise.py temporal "$bank" "$c"; done
done
python endpoint_noise.py temporal lock
python endpoint_noise_score.py temporal score
for bank in byol simclr imagenet50; do python endpoint_noise_score.py temporal "$bank"; done
python endpoint_noise_score.py temporal mlp
```
