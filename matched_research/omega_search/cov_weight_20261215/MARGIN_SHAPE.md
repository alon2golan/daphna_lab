# Two thresholds on the same margin

## Question and plan

The [consensus margin](CONSENSUS.md) was the strongest previous pooled clean MLP signal in the audit. The same trained classifier still trails published U-Herding on clean ImageNet50. The single and double geometric tests were unsuccessful on the strongest MLP reference. Test a different way to emphasize uncertain targets, with all geometric quantities held fixed. This is a response to the original suggestion to change the curvature of the uncertainty weight.

Use the same consensus margin implementation, features, training and calibration split, fixed seeds, first 100, shared kernel K on three balls, 100-image batches, selected set S and graph directions z. For target j take margin gap g=p1−p2 from the top two temperature-calibrated probabilities and let A indicate whether the predicted class agrees with its nearest labeled image. The current signal is u=1−Ag. The baseline and both new weights are

    omega_j = f(u_j) / (1 + sum over s in S of (z_s dot z_j)^2).

Freeze the numerator in each batch, update the denominator after each selected image and use every observed label. The only change is f.

* Consensus (control). f(u)=u.
* Both thresholds. f(u)=u². Squaring suppresses intermediate uncertainty and emphasizes scores nearest one.
* Either threshold. f(u)=1−(1−u)². Gives more attention to the intermediate cases.

To interpret these without fitting a parameter, draw independent uniform thresholds. The probability u exceeds one threshold is u. The probabilities it exceeds both or at least one are the two new multipliers. Compute the probabilities exactly. No random draw, additional classifier, test predictions or label correction is involved in acquisition. At u=0.4 the three values are 0.4, 0.16 and 0.64. At disagreement all are one.

Replay all five baseline orders and check the first 100, observed labels and annotation digests. Freeze both transformations and test on clean CIFAR-100 BYOL, SimCLR and ImageNet50 BYOL, with official fixed CIFAR-100N separately on each CIFAR bank. Check the clean training order before subsetting. Use original clean test labels. Compare to the exact parent and strongest per budget of the three reference families, additionally NPC for 1NN. Use steps of 100 through 1,400 and 1NN through 2,000. Choose the variant with the highest worst-bank mean validation gain against consensus under cosine 1NN, then mean across banks, before test scoring. Give this variant the identical 300-epoch CPU MLP check, independent of test outcome. No selection per bank or budget. These banks and fixed radii were explored earlier.

## Results

All five Consensus margin orders replayed exactly. The [locked histories](margin_shape_lock.csv) have SHA-256 1f926fc4ae067730cb937b203463871c8c34a82d4cf252ea1ccbf19dcb30f32b. Either threshold won the validation rule. Its mean gains against Consensus on held-out training images were +0.136 points on BYOL, +0.137 on SimCLR and +0.232 on ImageNet50. Both thresholds gave +0.064, +0.064 and −0.128. Neither choice uses a per-budget adjustment.

| Bank and annotations | Both vs three, 1NN | Either vs three, 1NN | Either vs Consensus, 1NN | Either vs three, MLP | Either vs Consensus, MLP |
|---|---:|---:|---:|---:|---:|
| CIFAR-100 BYOL clean | 7/14 +0.10 | 13/14 +0.62 | 12/14 +0.47 | 10/14 +0.41 | 8/14 +0.13 |
| CIFAR-100 SimCLR clean | 11/14 +0.53 | 12/14 +0.57 | 4/14 −0.11 | 12/14 +0.79 | 4/14 −0.15 |
| ImageNet50 BYOL clean | 7/14 +0.16 | 10/14 +0.19 | 4/14 −0.16 | 3/14 −0.19 | 8/14 +0.09 |
| CIFAR-100N BYOL | 13/14 +1.09 | 11/14 +0.62 | 6/14 −0.07 | 2/14 −0.80 | 3/14 −0.36 |
| CIFAR-100N SimCLR | 12/14 +0.85 | 11/14 +0.36 | 10/14 +0.29 | 5/14 −0.23 | 5/14 −0.06 |

The best of three uses the strongest MaxHerding, U-Herding (full and published) or fixed ProbCover control at each budget. Gains are percentage points. The clean 1NN comparison is 35/42 (+0.460) and MLP is 25/42 (+0.335). The isolated contribution of the new multiplier is small at 20/42 (+0.069) and 20/42 (+0.023) respectively. Adding NPC to 1NN gives 34/42 clean (+0.392) and 2/28 human (−4.020). Skip further parameter tuning on these test banks. [1NN table](margin_shape_summary.csv) and [MLP table](margin_shape_mlp_summary.csv).

## Reproduction

    for b in byol simclr imagenet50; do
        python margin_shape.py "$b" clean
        if [ "$b" != imagenet50 ]; then python margin_shape.py "$b" cifar100n; fi
    done
    python margin_shape_score.py valid
    python margin_shape_score.py test
    for b in byol simclr imagenet50; do
        for i in 0 1; do python margin_shape_score.py fit "$b" "$i" 2; done
    done
    python margin_shape_score.py report
    python test_two_chances.py
    python ../../../vast_herding_dashboard_20261120/test_chance_weight_panel.py
