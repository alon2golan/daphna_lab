# Can bootstrap uncertainty improve Netta’s NPC?

The released NPC selector counts newly covered images. The intervention changes only how much each newly covered image counts. If the nearest AUM-kept label is “bus” and a bootstrap replacement disagrees with it 80% of the time, the image contributes 0.8 under risk-only and 1.8 under additive. Ordinary NPC counts it as 1. Each arm buys its own next batch, trains the original AUM filter and then trains the released classifier. All methods receive one annotation per acquired image. Full equations and implementation checks are in [the protocol](PROTOCOL.md).

## Pilot results

The primary measure is the original 500-epoch NPC linear classifier’s accuracy on 10,000 clean test images. Entries show the candidate’s gain in percentage points at each label budget. Both candidates and controls start with the same first 100 examples. The release uses seed 0, and the five budgets come from one nested trajectory per arm.

| Noise | Weight | 400 | 800 | 1200 | 1600 | 2000 | Mean vs NPC | Wins vs NPC | Mean vs Weighted NPC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CIFAR-100N human | Risk-only | +2.40 | +2.69 | −2.26 | +0.15 | −0.93 | +0.41 | 3/5 | −0.52 |
| CIFAR-100N human | Additive | +1.82 | +2.80 | −0.98 | +1.56 | −0.07 | +1.03 | 3/5 | +0.10 |
| Symmetric 50% | Risk-only | −0.07 | +4.99 | +0.79 | −1.80 | −0.82 | +0.62 | 2/5 | +2.13 |
| Symmetric 50% | Additive | −2.63 | +1.59 | +0.44 | −1.28 | −1.77 | −0.73 | 2/5 | +0.78 |

Risk-only versus additive changes sign across pilot noise conditions. On CIFAR-100N its mean classifier difference is −0.62 points, with 1/5 wins. On symmetric 50% it is +1.35, with 4/5 wins. The +4.99 gain at 800 labels accounts for the positive mean against ordinary NPC on symmetric 50%. The secondary all-acquired 1NN differences against ordinary NPC are −0.62 and +0.45 for risk-only on human and symmetric 50%, and +0.09 and +0.39 for additive.

The separate one-batch diagnostic starts each arm from ordinary NPC’s saved state 100 purchases before each endpoint and reports the new all-acquired 1NN score. Its mean differences against NPC are +0.21 and +0.13 for risk-only on human and symmetric 50%, and +0.41 and +0.03 for additive. Each of the ten ordinary replays reproduced the observed next 100 purchases in order. [One-batch scores](forks.csv)

## Preregistered noise settings

Asymmetric 50% and symmetric 30% were registered before either variant ran there. They use the same seed and test set as the pilots, with a different training annotation vector in each condition.

| Noise | Weight | 400 | 800 | 1200 | 1600 | 2000 | Mean vs NPC | Wins vs NPC | Mean vs Weighted NPC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Asymmetric 50% | Risk-only | +0.23 | +2.63 | +0.26 | −0.13 | +0.14 | +0.63 | 4/5 | +0.07 |
| Asymmetric 50% | Additive | −0.49 | +5.37 | +1.31 | +1.21 | +0.43 | +1.57 | 4/5 | +1.01 |
| Symmetric 30% | Risk-only | +2.20 | +3.09 | −1.01 | −0.82 | −0.40 | +0.61 | 2/5 | +0.19 |
| Symmetric 30% | Additive | +3.35 | +1.27 | +0.36 | +0.31 | +0.78 | +1.21 | 5/5 | +0.79 |

Preserving the unit coverage term helps on both holdouts. Additive beats risk-only on the released classifier by 0.94 points on asymmetric 50% and 0.60 points on symmetric 30%, with four wins in five budgets each. Against released Weighted NPC, additive wins 4/5 asymmetric budgets, and wins three, ties one and loses one on symmetric 30%. Its all-acquired 1NN gains against ordinary NPC are +0.45 and +0.33 points respectively. Its AUM-kept 1NN gains are +1.16 and +0.81. Risk-only all-acquired 1NN loses 1.12 and 0.14 points in these same conditions.

Across the two pilots and two holdouts, additive wins 14/20 paired classifier cells against ordinary NPC, averaging +0.77 points. It wins nine of ten held-out cells, averaging +1.39 against ordinary NPC and +0.90 against Weighted NPC there. Its failure on symmetric 50% and its +0.10 gain against Weighted NPC on human labels limit the scope of that finding. Additional annotation draws or training seeds would be needed to estimate variation. All eight modified trajectories finished successfully and all 320 checkpoint histories for the four compared arms passed the integrity checks.

Every 100-label checkpoint, including absolute accuracies and both 1NN evaluations, appears in the [paired scores](paired.csv). See the [matched controls](controls.csv) for both the original Weighted NPC comparison and the direct weight comparison. The [integrity table](histories.csv) records checksums for each arm’s own fit inputs and purchased global rows.
