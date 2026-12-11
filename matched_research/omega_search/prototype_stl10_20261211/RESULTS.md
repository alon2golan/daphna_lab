# STL-10 SimCLR transfer

The four-budget screen passed symmetric noise at 20%, 30%, 40% and 50% in both independently generated draws. At budgets 100, 400, 800 and 1,400, the local-covariance class prototype won every noisy checkpoint against the per-budget strongest original comparator. Gains ranged from 1.63 to 2.71 percentage points when averaged within each noise rate and draw. On clean labels it won 1/4 and averaged −1.83 points.

The strongest opponent in 31/32 noisy cells was SimpleShot using exactly the same official MaxHerding choices. Released adaptive U-Herding with its native classifier supplied the remaining maximum. Local covariance relative to the matched global-covariance prototype averaged −0.18, +0.84, +1.96 and +3.62 points across both draws at 20%, 30%, 40% and 50%, respectively. The noisy head improvement over existing references and the incremental benefit of local geometry are separate questions.

The native classification controls trained on every observed label for 300 epochs and used the prespecified final checkpoint. The original NPC release has no STL-10 configuration. These results cover the official 5,000 labelable training images and 8,000 test images. They use a single frozen pretrained encoder and fit seed, with two distinct noise realizations.

## All 14 budgets

All 112 noisy checkpoints have paired results. The proposed readout beat the strongest available comparator in 112/112, averaging +1.90 pp. Both independent draws passed at every symmetric rate.

| Symmetric noise | Draw 21 mean gain | Draw 22 mean gain | Local vs matched global across both draws |
| --- | ---: | ---: | ---: |
| 20% | +1.65 pp | +1.61 pp | 5/28 wins, −0.76 pp |
| 30% | +1.81 pp | +1.68 pp | 8/28 wins, −0.13 pp |
| 40% | +2.04 pp | +1.93 pp | 13/28 wins, +0.81 pp |
| 50% | +2.33 pp | +2.14 pp | 23/28 wins, +2.14 pp |

SimpleShot was the strongest registered reference in 109/112 cells, released adaptive U-Herding with the native MLP in two, and full-pool classifier-weighted U-Herding with the native MLP in one. Global covariance is a matched diagnostic scored separately. At lower noise its prototype matches or exceeds the local version on most budgets. At 50% noise the local version has a direct advantage.

## Paired test-image intervals

Across noise rates 20–40%, the mean gain over same-acquisition SimpleShot was +1.79 pp (95% paired interval +1.54 to +2.06). The difference from global covariance was −0.03 pp (−0.27 to +0.22). At 50%, local gained +2.24 pp (+2.01 to +2.47) over SimpleShot and +2.14 pp (+1.87 to +2.40) over global. Across all rates, the respective gains were +1.90 pp (+1.66 to +2.15) and +0.51 pp (+0.28 to +0.75). Each of 10,000 stratified replicates resampled the same 8,000 images jointly across all evaluation cells. These intervals condition on the two noise draws and the fitted models. [Per-rate intervals](bootstrap.csv)
