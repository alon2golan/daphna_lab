# Does the same weight help each selector?

See the [new selection seeds and the published U-Herding comparison](VOTE_RESULTS.md).

For optimized plain ProbCover, see the [radius search and matched comparisons](RADIUS_RESULTS.md).

Strict wins / measured budgets, then mean change in percentage points. Ties count in the denominator. Each main curve uses one acquisition seed and the same original 300-epoch MLP within a pair. Only full curves enter the first two tables. See the Transfer view in Streamlit for partial curves.

## Shared Prototype Regret on clean labels

Both selectors use the same target weight. The best of three is the highest accuracy at each budget among MaxHerding, full-pool classifier U-Herding and ProbCover at 0.65. The wider panel adds released U-Herding, training-calibrated ProbCover, TypiClust, NPC and weighted NPC. The two NPC references retain their own training procedure.

| Dataset / features | Parent | vs parent | Ties | Losses | vs best of 3 | vs best of 8 |
|---|---|---|---|---|---|---|
| CIFAR-100 BYOL | ProbCover | 13/14 (+0.68) | 1 | 0 | 13/14 (+0.68) | 13/14 (+0.68) |
| CIFAR-100 BYOL | MaxHerding | 13/14 (+1.17) | 1 | 0 | 1/14 (-1.54) | 1/14 (-1.54) |
| CIFAR-100 SimCLR | ProbCover | 13/14 (+0.94) | 1 | 0 | 13/14 (+0.86) | 11/14 (+0.75) |
| CIFAR-100 SimCLR | MaxHerding | 13/14 (+1.08) | 1 | 0 | 11/14 (+0.35) | 11/14 (+0.24) |
| ImageNet50 BYOL | ProbCover | 13/14 (+5.52) | 1 | 0 | 0/14 (-4.62) | 0/14 (-5.23) |
| ImageNet50 BYOL | MaxHerding | 10/14 (+1.19) | 1 | 3 | 9/14 (+0.07) | 6/14 (-0.53) |
| CIFAR-100 Barlow Twins | ProbCover | 11/14 (+0.58) | 1 | 2 | 9/14 (+0.33) | — |
| CIFAR-100 Barlow Twins | MaxHerding | 12/14 (+1.98) | 1 | 1 | 12/14 (+0.13) | — |
| CIFAR-100 MoCo v2+ | ProbCover | 11/14 (+0.51) | 1 | 2 | 11/14 (+0.51) | — |
| CIFAR-100 MoCo v2+ | MaxHerding | 13/14 (+1.55) | 1 | 0 | 11/14 (+0.25) | — |

Across all five setups, 10/10 combinations improved on a majority of budgets with positive mean gain. 7/10 reached 12 wins and +0.50 pp. In total there were 122 strict wins, 10 first-batch ties and 8 losses against the respective parent. The wide reference panel is unavailable on the two extra encoders.

On the original three banks the two parent comparisons combined give 75 wins, 6 ties and 3 losses. The ten budgets outside the initial four-point screen give 58 wins out of 60. The orders are nested, so these counts describe the curves. They are not independent trials.

## Can training geometry choose the parent?

Use ProbCover when at least half the training targets have another point inside radius 0.65. Otherwise use MaxHerding. Apply Shared Prototype Regret throughout. This heuristic was chosen after seeing the first three banks and fixed before the two additional encoders. A pass requires 12/14 wins and +0.50 pp against the best of three on each bank.

| Dataset / features | Has a neighbor | Parent | vs best of 3 | vs best of 8 | Pass vs 3 |
|---|---|---|---|---|---|
| CIFAR-100 BYOL | 66.0% | ProbCover | 13/14 (+0.68) | 13/14 (+0.68) | Yes |
| CIFAR-100 SimCLR | 55.0% | ProbCover | 13/14 (+0.86) | 11/14 (+0.75) | Yes |
| ImageNet50 BYOL | 33.7% | MaxHerding | 9/14 (+0.07) | 6/14 (-0.53) | No |
| CIFAR-100 Barlow Twins | 56.8% | ProbCover | 9/14 (+0.33) | — | No |
| CIFAR-100 MoCo v2+ | 72.5% | ProbCover | 11/14 (+0.51) | — | No |

## Did the labeled sets actually change?

Compare the two sets of image IDs directly after verifying their ordered membership hashes. Each pair starts with the same 100 images. The counts below show how many of the 1,400 images selected with the new weight were absent from that parent's 1,400.

| Dataset / features | MaxHerding | ProbCover |
|---|---|---|
| CIFAR-100 BYOL | 739 | 692 |
| CIFAR-100 SimCLR | 789 | 673 |
| ImageNet50 BYOL | 965 | 864 |
| CIFAR-100 Barlow Twins | 758 | 627 |
| CIFAR-100 MoCo v2+ | 794 | 706 |

## Does the shared term help beyond prototype regret alone?

Hold the parent and the prototype vote calculation fixed. The only step changed here is multiplying the regret by the shared coverage factor. Compare this with adding the whole weight to a unit parent.

| Dataset / features | Parent | vs regret alone | vs shared adjusted margin | vs shared margin |
|---|---|---|---|---|
| CIFAR-100 BYOL | MaxHerding | 7/14 (-0.08) | 9/14 (+0.20) | 13/14 (+0.89) |
| CIFAR-100 BYOL | ProbCover | 3/14 (-0.15) | 13/14 (+0.58) | 8/14 (+0.21) |
| ImageNet50 BYOL | MaxHerding | 8/14 (-0.12) | 7/14 (+0.01) | 9/14 (-0.17) |
| ImageNet50 BYOL | ProbCover | 5/14 (-0.10) | 3/14 (-0.82) | 3/14 (-0.55) |
| CIFAR-100 SimCLR | MaxHerding | 8/14 (+0.10) | 4/14 (-0.37) | 9/14 (+0.11) |
| CIFAR-100 SimCLR | ProbCover | 11/14 (+0.82) | 2/14 (-0.22) | 6/14 (-0.08) |

## Limits of transfer

The ImageNet50 reference at 0.65 leaves 66% of images isolated. Choosing a radius by clean test 1NN introduces test selection bias, so those results are exploratory. Purity uses training geometry. Rows with a common radius reuse the same measurement. Released U-Herding starts with a different first batch than the two full-pool parents and retains its own adaptive bandwidth.

| Dataset / features | ProbCover radius rule | Radius | vs same radius | vs 3 with same radius |
|---|---|---|---|---|
| CIFAR-100 BYOL | Original | 0.65 | 13/14 (+0.68) | 13/14 (+0.68) |
| ImageNet50 BYOL | Original | 0.65 | 13/14 (+5.52) | 0/14 (-4.62) |
| CIFAR-100 SimCLR | Original | 0.65 | 13/14 (+0.94) | 13/14 (+0.86) |
| CIFAR-100 BYOL | Purity | 0.50 | 9/14 (+0.70) | 6/14 (-0.41) |
| ImageNet50 BYOL | Purity | 0.65 | 13/14 (+5.52) | 0/14 (-4.62) |
| CIFAR-100 SimCLR | Purity | 0.50 | 13/14 (+2.15) | 2/14 (-1.37) |
| CIFAR-100 BYOL | Test-tuned | 0.60 | 3/14 (-0.10) | 3/14 (-0.10) |
| ImageNet50 BYOL | Test-tuned | 0.85 | 11/14 (+0.76) | 5/14 (-0.13) |
| CIFAR-100 SimCLR | Test-tuned | 0.65 | 13/14 (+0.94) | 13/14 (+0.86) |


| Shared regret in released U-Herding | vs released U-Herding | vs best of 3 |
|---|---|---|
| CIFAR-100 BYOL | 1/4 (-1.45) | 0/4 (-3.95) |
| ImageNet50 BYOL | 0/4 (-1.37) | 1/4 (-0.68) |
| CIFAR-100 SimCLR | 0/4 (-2.54) | 0/4 (-3.43) |

## Giving a vote to isolated targets

When a full curve is pending, use the four prespecified budgets. Released U-Herding can beat the other three at the initial 100 labels before the weight has any effect. Use the matched parent column to isolate the contribution of the weight.

| Dataset / features | Parent | Weight | vs parent | vs best of 3 | vs best of 8 |
|---|---|---|---|---|---|
| CIFAR-100 BYOL | MaxHerding | Uncertainty when coverage is unshared | 2/4 (+0.26) | 0/4 (-2.65) | 0/4 (-2.65) |
| CIFAR-100 BYOL | ProbCover | Uncertainty when coverage is unshared | 3/4 (+0.38) | 3/4 (+0.38) | 3/4 (+0.38) |
| CIFAR-100 BYOL | Released U-Herding | Uncertainty when coverage is unshared | 0/4 (-0.47) | 0/4 (-2.96) | 0/4 (-2.96) |
| CIFAR-100 BYOL | MaxHerding | Direct uncertainty | 11/14 (+0.98) | 1/14 (-1.73) | 1/14 (-1.73) |
| CIFAR-100 BYOL | ProbCover | Direct uncertainty | 12/14 (+0.55) | 12/14 (+0.55) | 12/14 (+0.55) |
| CIFAR-100 BYOL | MaxHerding | Own regret | 3/4 (+1.41) | 0/4 (-1.50) | 0/4 (-1.50) |
| CIFAR-100 BYOL | ProbCover | Own regret | 2/4 (+0.17) | 2/4 (+0.17) | 2/4 (+0.17) |
| ImageNet50 BYOL | MaxHerding | Uncertainty when coverage is unshared | 3/4 (+1.16) | 2/4 (+0.24) | 2/4 (-0.45) |
| ImageNet50 BYOL | ProbCover | Uncertainty when coverage is unshared | 3/4 (+4.79) | 0/4 (-5.78) | 0/4 (-6.47) |
| ImageNet50 BYOL | Released U-Herding | Uncertainty when coverage is unshared | 9/14 (+0.11) | 13/14 (+0.71) | 9/14 (+0.10) |
| ImageNet50 BYOL | MaxHerding | Direct uncertainty | 11/14 (+0.99) | 5/14 (-0.13) | 1/14 (-0.73) |
| ImageNet50 BYOL | ProbCover | Direct uncertainty | 13/14 (+6.12) | 0/14 (-4.03) | 0/14 (-4.63) |
| ImageNet50 BYOL | MaxHerding | Own regret | 2/4 (+0.56) | 2/4 (-0.36) | 1/4 (-1.05) |
| ImageNet50 BYOL | ProbCover | Own regret | 3/4 (+4.22) | 0/4 (-6.35) | 0/4 (-7.04) |
| CIFAR-100 SimCLR | MaxHerding | Uncertainty when coverage is unshared | 1/4 (-0.20) | 1/4 (-0.99) | 1/4 (-1.10) |
| CIFAR-100 SimCLR | ProbCover | Uncertainty when coverage is unshared | 3/4 (+0.46) | 3/4 (+0.46) | 2/4 (+0.35) |
| CIFAR-100 SimCLR | Released U-Herding | Uncertainty when coverage is unshared | 0/4 (-0.49) | 0/4 (-1.39) | 0/4 (-1.50) |
| CIFAR-100 SimCLR | MaxHerding | Direct uncertainty | 12/14 (+0.60) | 6/14 (-0.13) | 6/14 (-0.24) |
| CIFAR-100 SimCLR | ProbCover | Direct uncertainty | 13/14 (+0.96) | 13/14 (+0.89) | 12/14 (+0.78) |
| CIFAR-100 SimCLR | MaxHerding | Own regret | 3/4 (+0.90) | 3/4 (+0.11) | 2/4 (+0.00) |
| CIFAR-100 SimCLR | ProbCover | Own regret | 3/4 (+0.61) | 3/4 (+0.61) | 3/4 (+0.50) |

## Full-pool family chosen by training coverage

If at least half the images have a neighbor in the training ball, use shared regret with ProbCover. Otherwise use the background-adjusted margin inside full-pool U-Herding. This changes the sparse branch of the preceding rule. The same decision holds throughout all 14 budgets. The parent column keeps the same choice and restores each original weight. The fourth control adds released U-Herding to the three full-pool references.

These are exploratory comparisons. Earlier results informed the rule. Check the separate matched seed runs and the additional feature banks before drawing a conclusion. A pass in the three-reference column alone cannot establish a lead over released U-Herding.

| Dataset / features | Labels | Parent | vs parent | vs 3 | vs 4 | vs 8 |
|---|---|---|---|---|---|---|
| CIFAR-100 BYOL | Clean | ProbCover | 13/14 (+0.68) | 13/14 (+0.68) | 13/14 (+0.68) | 13/14 (+0.68) |
| CIFAR-100 Barlow Twins | Clean | ProbCover | 11/14 (+0.58) | 9/14 (+0.33) | — | — |
| CIFAR-100 MoCo v2+ | Clean | ProbCover | 11/14 (+0.51) | 11/14 (+0.51) | — | — |
| CIFAR-100 SimCLR | Clean | ProbCover | 13/14 (+0.94) | 13/14 (+0.86) | 11/14 (+0.75) | 11/14 (+0.75) |
| ImageNet50 BYOL | Clean | Full-pool U-Herding | 12/14 (+0.63) | 12/14 (+0.63) | 9/14 (+0.03) | 9/14 (+0.03) |
| CIFAR-100 BYOL | CIFAR-100N | ProbCover | 13/14 (+1.37) | 10/14 (+0.74) | 10/14 (+0.74) | 6/14 (-0.18) |
| CIFAR-100 Barlow Twins | CIFAR-100N | ProbCover | 12/14 (+1.53) | 12/14 (+1.30) | — | — |
| CIFAR-100 MoCo v2+ | CIFAR-100N | ProbCover | 10/14 (+0.64) | 5/14 (-0.11) | — | — |
| CIFAR-100 SimCLR | CIFAR-100N | ProbCover | 13/14 (+1.10) | 7/14 (+0.31) | 7/14 (+0.12) | 4/14 (-0.21) |

### Matched repeats of the full-pool family

Each budget compares the candidate with the strongest of the same three controls under the same seed. Average these paired differences at each budget and count strict wins. The new-seed column excludes the pilot seed. A cell requires all 14 budgets. Partial curves appear in [the measured pairs](rule_pairs.csv).

| Dataset / features | Labels | Seed 0 | Seed 1 | Seed 2 | New seeds | All seeds |
|---|---|---|---|---|---|---|
| CIFAR-100 BYOL | CIFAR-100N | 10/14 (+0.73) | 13/14 (+0.72) | 12/14 (+1.41) | 12/14 (+1.07) | 12/14 (+0.95) |
| CIFAR-100 SimCLR | CIFAR-100N | 7/14 (+0.31) | 4/14 (-0.19) | 4/14 (-0.35) | 4/14 (-0.27) | 4/14 (-0.08) |
| CIFAR-100 BYOL | Clean | 13/14 (+0.68) | 13/14 (+0.87) | 12/14 (+0.65) | 13/14 (+0.76) | 13/14 (+0.73) |
| ImageNet50 BYOL | Clean | 11/14 (+0.61) | 4/14 (-0.27) | 9/14 (+0.44) | 7/14 (+0.09) | 11/14 (+0.26) |
| CIFAR-100 SimCLR | Clean | 13/14 (+0.86) | 12/14 (+0.73) | 13/14 (+0.75) | 13/14 (+0.74) | 13/14 (+0.78) |

## Top-two weights on clean labels

Four initial MLP budgets, 100, 400, 800 and 1,400. Evidence multiplies adjusted Gini by the mass above background. Affinity takes its square root. The Gini comparison holds the parent fixed. A dash indicates a missing paired control. The full-pool U column uses the classifier margin. The fourth control is the authors’ released adaptive U-Herding. A lead at 100 against the three standard controls can come entirely from that selector's first batch.

The last column records which four-point advancement criterion was met. Only the parent column measures the improvement to the starting selector. Additional comparison curves for the same parent or human condition can be included even when they miss the criterion.

| Dataset / features | Parent | Weight | vs parent | vs Gini | vs full-pool U | vs 3 | vs 4 | vs 8 | Advance |
|---|---|---|---|---|---|---|---|---|---|
| CIFAR-100 BYOL | MaxHerding | Affinity | 3/4 (+0.46) | 0/4 (-0.21) | 2/4 (+0.12) | 0/4 (-2.44) | 0/4 (-2.44) | 0/4 (-2.44) | No |
| CIFAR-100 BYOL | MaxHerding | Evidence | 2/4 (+0.21) | 0/4 (-0.46) | 1/4 (-0.14) | 0/4 (-2.70) | 0/4 (-2.70) | 0/4 (-2.70) | No |
| CIFAR-100 BYOL | ProbCover | Affinity | 2/4 (+0.11) | 1/4 (-0.07) | 4/4 (+2.67) | 2/4 (+0.11) | 2/4 (+0.11) | 2/4 (+0.11) | No |
| CIFAR-100 BYOL | ProbCover | Evidence | 1/4 (-0.55) | 0/4 (-0.72) | 4/4 (+2.02) | 1/4 (-0.55) | 1/4 (-0.55) | 1/4 (-0.55) | No |
| CIFAR-100 BYOL | Released U-Herding | Affinity | 1/4 (-0.07) | 1/4 (+0.03) | 1/4 (-0.01) | 0/4 (-2.57) | 0/4 (-2.57) | 0/4 (-2.57) | No |
| CIFAR-100 BYOL | Released U-Herding | Evidence | 0/4 (-3.90) | 0/4 (-3.80) | 0/4 (-3.83) | 0/4 (-6.40) | 0/4 (-6.40) | 0/4 (-6.40) | No |
| ImageNet50 BYOL | MaxHerding | Affinity | 3/4 (+1.07) | 0/4 (-0.30) | 3/4 (+0.15) | 3/4 (+0.15) | 1/4 (-0.54) | 1/4 (-0.54) | Parent |
| ImageNet50 BYOL | MaxHerding | Evidence | 3/4 (+1.06) | 1/4 (-0.31) | 3/4 (+0.14) | 3/4 (+0.14) | 1/4 (-0.55) | 1/4 (-0.55) | Parent |
| ImageNet50 BYOL | ProbCover | Affinity | 3/4 (+4.52) | 0/4 (-0.97) | 0/4 (-6.05) | 0/4 (-6.05) | 0/4 (-6.74) | 0/4 (-6.74) | Parent |
| ImageNet50 BYOL | ProbCover | Evidence | 2/4 (+2.71) | 0/4 (-2.78) | 0/4 (-7.86) | 0/4 (-7.86) | 0/4 (-8.55) | 0/4 (-8.55) | No |
| ImageNet50 BYOL | Released U-Herding | Affinity | 1/4 (+0.15) | 1/4 (-0.41) | 3/4 (+0.84) | 3/4 (+0.84) | 1/4 (+0.15) | 1/4 (+0.15) | Best of 3 |
| ImageNet50 BYOL | Released U-Herding | Evidence | 0/4 (-0.85) | 0/4 (-1.41) | 2/4 (-0.16) | 2/4 (-0.16) | 0/4 (-0.85) | 0/4 (-0.85) | No |
| CIFAR-100 SimCLR | MaxHerding | Affinity | 2/4 (+0.02) | 3/4 (+0.08) | 3/4 (+0.19) | 0/4 (-0.77) | 0/4 (-0.88) | 0/4 (-0.88) | No |
| CIFAR-100 SimCLR | MaxHerding | Evidence | 2/4 (-0.03) | 2/4 (+0.03) | 2/4 (+0.14) | 0/4 (-0.82) | 0/4 (-0.93) | 0/4 (-0.93) | No |
| CIFAR-100 SimCLR | ProbCover | Affinity | 3/4 (+0.28) | 2/4 (+0.19) | 4/4 (+1.23) | 3/4 (+0.28) | 2/4 (+0.17) | 2/4 (+0.17) | No |
| CIFAR-100 SimCLR | ProbCover | Evidence | 0/4 (-0.56) | 1/4 (-0.65) | 3/4 (+0.39) | 0/4 (-0.56) | 0/4 (-0.67) | 0/4 (-0.67) | No |
| CIFAR-100 SimCLR | Released U-Herding | Affinity | 0/4 (-0.50) | 0/4 (-0.42) | 1/4 (-0.44) | 0/4 (-1.39) | 0/4 (-1.50) | 0/4 (-1.50) | No |
| CIFAR-100 SimCLR | Released U-Herding | Evidence | 0/4 (-3.17) | 0/4 (-3.09) | 1/4 (-3.12) | 0/4 (-4.07) | 0/4 (-4.18) | 0/4 (-4.18) | No |


| Dataset / features | Parent | Weight | All vs parent | Ten added vs parent | vs Gini | vs 3 | vs 4 | vs 8 |
|---|---|---|---|---|---|---|---|---|
| ImageNet50 BYOL | MaxHerding | Affinity | 12/14 (+1.21) | 9/10 (+1.27) | 4/14 (-0.35) | 8/14 (+0.10) | 1/14 (-0.51) | 1/14 (-0.51) |
| ImageNet50 BYOL | MaxHerding | Evidence | 12/14 (+1.22) | 9/10 (+1.28) | 4/14 (-0.34) | 10/14 (+0.10) | 4/14 (-0.50) | 4/14 (-0.50) |
| ImageNet50 BYOL | ProbCover | Affinity | 13/14 (+6.01) | 10/10 (+6.60) | 1/14 (-0.72) | 0/14 (-4.13) | 0/14 (-4.74) | 0/14 (-4.74) |
| ImageNet50 BYOL | Released U-Herding | Affinity | 6/14 (+0.04) | 5/10 (+0.00) | 5/14 (-0.23) | 12/14 (+0.63) | 6/14 (+0.03) | 6/14 (+0.03) |

## Effects of one extra term on clean labels

Direct uncertainty adds a classifier vote to shared regret. Shared Gini adds the shared coverage factor to adjusted Gini. Compare to the preceding weight with the same parent. Only pairs with all 14 budgets enter this table.

| Dataset / features | Parent | Weight | vs parent | vs previous weight | Ten added vs previous | vs 3 | vs 8 |
|---|---|---|---|---|---|---|---|
| CIFAR-100 BYOL | MaxHerding | Direct uncertainty | 11/14 (+0.98) | 5/14 (-0.19) | 3/10 (-0.28) | 1/14 (-1.73) | 1/14 (-1.73) |
| CIFAR-100 BYOL | MaxHerding | Shared Gini | 12/14 (+0.73) | 8/14 (+0.29) | 5/10 (+0.30) | 0/14 (-1.98) | 0/14 (-1.98) |
| CIFAR-100 BYOL | ProbCover | Direct uncertainty | 12/14 (+0.55) | 4/14 (-0.13) | 2/10 (-0.20) | 12/14 (+0.55) | 12/14 (+0.55) |
| CIFAR-100 BYOL | ProbCover | Shared Gini | 12/14 (+0.31) | 9/14 (+0.35) | 8/10 (+0.41) | 12/14 (+0.31) | 12/14 (+0.31) |
| ImageNet50 BYOL | MaxHerding | Direct uncertainty | 11/14 (+0.99) | 4/14 (-0.20) | 3/10 (-0.30) | 5/14 (-0.13) | 1/14 (-0.73) |
| ImageNet50 BYOL | MaxHerding | Shared Gini | 13/14 (+1.43) | 5/14 (-0.12) | 5/10 (-0.02) | 10/14 (+0.32) | 5/14 (-0.29) |
| ImageNet50 BYOL | ProbCover | Direct uncertainty | 13/14 (+6.12) | 9/14 (+0.60) | 6/10 (+0.66) | 0/14 (-4.03) | 0/14 (-4.63) |
| ImageNet50 BYOL | ProbCover | Shared Gini | 13/14 (+6.09) | 1/14 (-0.63) | 1/10 (-0.57) | 0/14 (-4.05) | 0/14 (-4.65) |
| CIFAR-100 SimCLR | MaxHerding | Direct uncertainty | 12/14 (+0.60) | 5/14 (-0.48) | 4/10 (-0.50) | 6/14 (-0.13) | 6/14 (-0.24) |
| CIFAR-100 SimCLR | MaxHerding | Shared Gini | 13/14 (+1.02) | 13/14 (+1.08) | 10/10 (+1.16) | 10/14 (+0.29) | 9/14 (+0.18) |
| CIFAR-100 SimCLR | ProbCover | Direct uncertainty | 13/14 (+0.96) | 6/14 (+0.03) | 6/10 (+0.07) | 13/14 (+0.89) | 12/14 (+0.78) |
| CIFAR-100 SimCLR | ProbCover | Shared Gini | 12/14 (+1.19) | 13/14 (+0.96) | 10/10 (+1.03) | 12/14 (+1.12) | 12/14 (+1.01) |

## Top-two weights on CIFAR-100N

Four initial MLP budgets, 100, 400, 800 and 1,400. Evidence multiplies adjusted Gini by the mass above background. Affinity takes its square root. The Gini comparison holds the parent fixed. A dash indicates a missing paired control. The full-pool U column uses the classifier margin. The fourth control is the authors’ released adaptive U-Herding. A lead at 100 against the three standard controls can come entirely from that selector's first batch.

The last column records which four-point advancement criterion was met. Only the parent column measures the improvement to the starting selector. Additional comparison curves for the same parent or human condition can be included even when they miss the criterion.

| Dataset / features | Parent | Weight | vs parent | vs Gini | vs full-pool U | vs 3 | vs 4 | vs 8 | Advance |
|---|---|---|---|---|---|---|---|---|---|
| CIFAR-100 BYOL | MaxHerding | Affinity | 3/4 (+0.55) | 2/4 (+0.31) | 2/4 (-0.03) | 1/4 (-1.14) | 1/4 (-1.14) | 0/4 (-1.51) | Parent |
| CIFAR-100 BYOL | MaxHerding | Evidence | 2/4 (+0.60) | 2/4 (+0.36) | 1/4 (+0.02) | 0/4 (-1.09) | 0/4 (-1.09) | 0/4 (-1.46) | No |
| CIFAR-100 BYOL | ProbCover | Affinity | 3/4 (+1.19) | 3/4 (+0.58) | 4/4 (+1.45) | 3/4 (+0.34) | 3/4 (+0.34) | 1/4 (-0.03) | Parent |
| CIFAR-100 BYOL | ProbCover | Evidence | 1/4 (-0.52) | 0/4 (-1.13) | 2/4 (-0.26) | 0/4 (-1.37) | 0/4 (-1.37) | 0/4 (-1.74) | No |
| CIFAR-100 BYOL | Released U-Herding | Affinity | 3/4 (+1.12) | 2/4 (+0.15) | 2/4 (-0.30) | 1/4 (-1.41) | 1/4 (-1.41) | 0/4 (-1.78) | Parent |
| CIFAR-100 BYOL | Released U-Herding | Evidence | 0/4 (-3.98) | 0/4 (-4.95) | 0/4 (-5.40) | 0/4 (-6.51) | 0/4 (-6.51) | 0/4 (-6.88) | No |
| CIFAR-100 SimCLR | MaxHerding | Affinity | 1/4 (-0.14) | 1/4 (-0.24) | 2/4 (-0.03) | 1/4 (-1.02) | 1/4 (-1.09) | 1/4 (-1.60) | No |
| CIFAR-100 SimCLR | MaxHerding | Evidence | 1/4 (-0.59) | 1/4 (-0.68) | 1/4 (-0.48) | 1/4 (-1.46) | 1/4 (-1.54) | 0/4 (-2.04) | No |
| CIFAR-100 SimCLR | ProbCover | Affinity | 3/4 (+0.57) | 2/4 (+0.34) | 3/4 (+0.94) | 1/4 (-0.05) | 1/4 (-0.12) | 0/4 (-0.63) | Parent |
| CIFAR-100 SimCLR | ProbCover | Evidence | 0/4 (-0.77) | 0/4 (-1.00) | 1/4 (-0.40) | 0/4 (-1.39) | 0/4 (-1.46) | 0/4 (-1.97) | No |
| CIFAR-100 SimCLR | Released U-Herding | Affinity | 0/4 (-0.59) | 2/4 (+0.28) | 1/4 (-0.62) | 0/4 (-1.60) | 0/4 (-1.68) | 0/4 (-2.18) | No |
| CIFAR-100 SimCLR | Released U-Herding | Evidence | 0/4 (-2.97) | 0/4 (-2.10) | 1/4 (-2.99) | 0/4 (-3.98) | 0/4 (-4.05) | 0/4 (-4.56) | No |

## Effects of one extra term on CIFAR-100N

Direct uncertainty adds a classifier vote to shared regret. Shared Gini adds the shared coverage factor to adjusted Gini. Compare to the preceding weight with the same parent. Only pairs with all 14 budgets enter this table.

| Dataset / features | Parent | Weight | vs parent | vs previous weight | Ten added vs previous | vs 3 | vs 8 |
|---|---|---|---|---|---|---|---|
| CIFAR-100 BYOL | MaxHerding | Direct uncertainty | 11/14 (+0.64) | 5/14 (-0.14) | 3/10 (-0.18) | 6/14 (-1.08) | 1/14 (-1.99) |
| CIFAR-100 BYOL | MaxHerding | Shared Gini | 8/14 (+0.14) | 6/14 (-0.46) | 4/10 (-0.67) | 4/14 (-1.58) | 0/14 (-2.50) |
| CIFAR-100 BYOL | ProbCover | Direct uncertainty | 11/14 (+1.15) | 7/14 (-0.23) | 5/10 (-0.22) | 9/14 (+0.51) | 3/14 (-0.40) |
| CIFAR-100 BYOL | ProbCover | Shared Gini | 10/14 (+0.60) | 9/14 (+0.27) | 6/10 (+0.23) | 9/14 (-0.03) | 3/14 (-0.95) |
| CIFAR-100 SimCLR | MaxHerding | Direct uncertainty | 13/14 (+1.52) | 8/14 (+0.26) | 7/10 (+0.32) | 13/14 (+1.18) | 12/14 (+0.66) |
| CIFAR-100 SimCLR | MaxHerding | Shared Gini | 8/14 (+0.70) | 9/14 (+0.63) | 7/10 (+0.64) | 6/14 (+0.36) | 5/14 (-0.16) |
| CIFAR-100 SimCLR | ProbCover | Direct uncertainty | 13/14 (+1.04) | 6/14 (-0.06) | 5/10 (-0.02) | 7/14 (+0.25) | 5/14 (-0.27) |
| CIFAR-100 SimCLR | ProbCover | Shared Gini | 13/14 (+1.10) | 13/14 (+0.67) | 10/10 (+0.72) | 9/14 (+0.31) | 3/14 (-0.21) |

## Classifier sensitivity on the same clean orders

Refit all arms together at 100, 300, 700 and 1,100 labels. A row requires all three evaluation seeds. Count a win at each budget after averaging paired changes across the seeds. These repeats hold the selected images fixed.

| Dataset / features | Parent | vs parent | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|---|---|
| CIFAR-100 BYOL | MaxHerding | 3/4 (+1.07) | +0.88 | +1.25 | +1.08 |
| CIFAR-100 BYOL | ProbCover | 3/4 (+0.47) | +0.57 | +0.34 | +0.51 |
| ImageNet50 BYOL | MaxHerding | 2/4 (+0.59) | +0.77 | +0.39 | +0.61 |
| ImageNet50 BYOL | ProbCover | 3/4 (+5.13) | +4.99 | +5.14 | +5.27 |
| CIFAR-100 SimCLR | MaxHerding | 3/4 (+0.71) | +0.65 | +0.81 | +0.66 |
| CIFAR-100 SimCLR | ProbCover | 3/4 (+0.84) | +0.71 | +0.96 | +0.84 |

Over 84 fresh seed-zero clean fits, the absolute difference from the archived accuracy averaged 0.016 pp and reached 0.32 pp. Its cause is unresolved. Each fresh comparison uses contemporaneous controls.

## New acquisition runs

Each cell compares the weighted selector with its own parent on four budgets. Seed zero uses the original labeled sets and a fresh matched evaluation. Subsequent seeds retrain both the acquisition head and the evaluation MLP, including a fresh full-pool U-Herding trajectory. The split and label vector stay fixed.

| Dataset / features | Parent | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|---|
| CIFAR-100 BYOL | MaxHerding | 3/4 (+0.88) | 3/4 (+1.23) | 3/4 (+1.17) |
| CIFAR-100 BYOL | ProbCover | 3/4 (+0.57) | 3/4 (+0.67) | 3/4 (+0.55) |
| ImageNet50 BYOL | MaxHerding | 2/4 (+0.77) | 2/4 (+0.30) | 2/4 (+0.83) |
| ImageNet50 BYOL | ProbCover | 3/4 (+4.99) | 3/4 (+4.80) | 3/4 (+5.24) |
| CIFAR-100 SimCLR | MaxHerding | 3/4 (+0.65) | 3/4 (+0.90) | 3/4 (+0.89) |
| CIFAR-100 SimCLR | ProbCover | 3/4 (+0.71) | 3/4 (+0.77) | 3/4 (+0.57) |

## Acquisition and evaluation both repeated

Three paired seeds at four budgets. At each budget take the mean of the three paired differences, determining the strongest reference per seed first.

| Dataset / features | Parent | vs parent | vs best of 3 |
|---|---|---|---|
| CIFAR-100 BYOL | MaxHerding | 3/4 (+1.09) | 0/4 (-2.00) |
| CIFAR-100 BYOL | ProbCover | 3/4 (+0.60) | 3/4 (+0.60) |
| ImageNet50 BYOL | MaxHerding | 2/4 (+0.63) | 2/4 (+0.00) |
| ImageNet50 BYOL | ProbCover | 3/4 (+5.01) | 0/4 (-6.48) |
| CIFAR-100 SimCLR | MaxHerding | 3/4 (+0.81) | 3/4 (-0.01) |
| CIFAR-100 SimCLR | ProbCover | 3/4 (+0.68) | 3/4 (+0.64) |

## Human annotations

CIFAR-100N uses the same official human fine labels for every seed and arm, with the full clean vector checked before indexing. Test labels stay clean. Only completed 14-budget curves are shown.

| Dataset / features | Parent | vs parent | vs best of 3 |
|---|---|---|---|
| CIFAR-100 Barlow Twins | MaxHerding | 10/14 (+0.84) | 9/14 (-0.32) |
| CIFAR-100 Barlow Twins | ProbCover | 12/14 (+1.53) | 12/14 (+1.30) |
| CIFAR-100 BYOL | MaxHerding | 11/14 (+0.78) | 5/14 (-0.94) |
| CIFAR-100 BYOL | ProbCover | 13/14 (+1.37) | 10/14 (+0.74) |
| CIFAR-100 MoCo v2+ | MaxHerding | 12/14 (+1.92) | 11/14 (+0.99) |
| CIFAR-100 MoCo v2+ | ProbCover | 10/14 (+0.64) | 5/14 (-0.11) |
| CIFAR-100 SimCLR | MaxHerding | 13/14 (+1.26) | 13/14 (+0.92) |
| CIFAR-100 SimCLR | ProbCover | 13/14 (+1.10) | 7/14 (+0.31) |

## Synthetic noise

A cell needs 100, 400, 800 and 1,400 labels. Each rate uses the same fixed noise vector across methods. Entries compare with the matched parent. A dash means the four-point check is incomplete.

| Dataset / features | Parent | Noise | 20% | 30% | 40% | 50% |
|---|---|---|---|---|---|---|
| CIFAR-100 BYOL | MaxHerding | Symmetric | 3/4 (+0.82) | 1/4 (+0.04) | 3/4 (+2.28) | 3/4 (+1.38) |
| CIFAR-100 BYOL | MaxHerding | Asymmetric | 3/4 (+1.38) | 3/4 (+1.57) | 3/4 (+2.13) | 3/4 (+1.27) |
| CIFAR-100 BYOL | ProbCover | Symmetric | 3/4 (+0.76) | 1/4 (-0.30) | 0/4 (-0.49) | 2/4 (+0.10) |
| CIFAR-100 BYOL | ProbCover | Asymmetric | 2/4 (-0.21) | 2/4 (+0.61) | 3/4 (+1.14) | 3/4 (+1.62) |
| ImageNet50 BYOL | MaxHerding | Symmetric | 3/4 (+2.10) | 3/4 (+1.60) | 3/4 (+1.17) | 1/4 (-1.26) |
| ImageNet50 BYOL | MaxHerding | Asymmetric | 2/4 (+0.58) | 2/4 (+0.93) | 0/4 (-1.73) | 1/4 (-0.92) |
| ImageNet50 BYOL | ProbCover | Symmetric | 3/4 (+4.18) | 3/4 (+2.49) | 3/4 (+2.79) | 3/4 (+2.82) |
| ImageNet50 BYOL | ProbCover | Asymmetric | 3/4 (+4.27) | 3/4 (+3.39) | 3/4 (+1.30) | 1/4 (+0.13) |
| CIFAR-100 SimCLR | MaxHerding | Symmetric | 3/4 (+1.04) | 2/4 (+0.16) | 3/4 (+0.95) | 2/4 (+0.21) |
| CIFAR-100 SimCLR | MaxHerding | Asymmetric | 3/4 (+0.83) | 3/4 (+0.83) | 3/4 (+1.17) | 2/4 (+0.25) |
| CIFAR-100 SimCLR | ProbCover | Symmetric | 3/4 (+1.03) | 3/4 (+0.30) | 2/4 (+0.21) | 0/4 (-0.84) |
| CIFAR-100 SimCLR | ProbCover | Asymmetric | 3/4 (+0.73) | 2/4 (+0.14) | 2/4 (+0.60) | 2/4 (+0.22) |

## Completed symmetric curves

Compare the 14-budget result to the ten added budgets alone. All four rates were queued regardless of the initial differences. Omitted rows are incomplete.

| Dataset / features | Parent | Rate | vs parent | Ten added vs parent | vs best of 3 | vs best of 8 |
|---|---|---|---|---|---|---|
| CIFAR-100 BYOL | MaxHerding | 20% | 12/14 (+0.67) | 9/10 (+0.61) | 0/14 (-2.10) | 0/14 (-2.91) |
| CIFAR-100 BYOL | MaxHerding | 30% | 6/14 (-0.07) | 5/10 (-0.12) | 1/14 (-2.70) | 0/14 (-3.54) |
| CIFAR-100 BYOL | MaxHerding | 40% | 13/14 (+2.29) | 10/10 (+2.30) | 1/14 (-1.72) | 0/14 (-2.53) |
| CIFAR-100 BYOL | MaxHerding | 50% | 13/14 (+1.56) | 10/10 (+1.63) | 6/14 (-0.45) | 0/14 (-3.12) |
| CIFAR-100 BYOL | ProbCover | 20% | 12/14 (+1.04) | 9/10 (+1.15) | 12/14 (+1.04) | 9/14 (+0.23) |
| CIFAR-100 BYOL | ProbCover | 30% | 5/14 (-0.54) | 4/10 (-0.64) | 4/14 (-0.68) | 3/14 (-1.52) |
| CIFAR-100 BYOL | ProbCover | 40% | 1/14 (-0.78) | 1/10 (-0.89) | 1/14 (-0.78) | 0/14 (-1.59) |
| CIFAR-100 BYOL | ProbCover | 50% | 9/14 (+0.57) | 7/10 (+0.75) | 9/14 (+0.21) | 0/14 (-2.46) |
| ImageNet50 BYOL | MaxHerding | 20% | 12/14 (+2.40) | 9/10 (+2.52) | 10/14 (+0.89) | 7/14 (+0.13) |
| ImageNet50 BYOL | MaxHerding | 30% | 12/14 (+1.79) | 9/10 (+1.87) | 12/14 (+0.97) | 7/14 (+0.08) |
| ImageNet50 BYOL | MaxHerding | 40% | 9/14 (+1.13) | 6/10 (+1.12) | 5/14 (-0.19) | 5/14 (-0.42) |
| ImageNet50 BYOL | MaxHerding | 50% | 2/14 (-1.31) | 1/10 (-1.32) | 0/14 (-1.95) | 0/14 (-2.68) |
| ImageNet50 BYOL | ProbCover | 20% | 13/14 (+5.53) | 10/10 (+6.06) | 0/14 (-3.90) | 0/14 (-4.66) |
| ImageNet50 BYOL | ProbCover | 30% | 13/14 (+3.60) | 10/10 (+4.04) | 0/14 (-3.92) | 0/14 (-4.81) |
| ImageNet50 BYOL | ProbCover | 40% | 12/14 (+2.98) | 9/10 (+3.05) | 0/14 (-5.33) | 0/14 (-5.55) |
| ImageNet50 BYOL | ProbCover | 50% | 13/14 (+4.32) | 10/10 (+4.92) | 0/14 (-4.28) | 0/14 (-5.01) |
| CIFAR-100 SimCLR | MaxHerding | 20% | 13/14 (+1.06) | 10/10 (+1.06) | 7/14 (+0.28) | 2/14 (-1.06) |
| CIFAR-100 SimCLR | MaxHerding | 30% | 9/14 (+0.32) | 7/10 (+0.38) | 2/14 (-0.70) | 1/14 (-2.20) |
| CIFAR-100 SimCLR | MaxHerding | 40% | 13/14 (+1.49) | 10/10 (+1.71) | 4/14 (-0.22) | 1/14 (-1.46) |
| CIFAR-100 SimCLR | MaxHerding | 50% | 8/14 (-0.02) | 6/10 (-0.11) | 0/14 (-2.48) | 0/14 (-4.66) |
| CIFAR-100 SimCLR | ProbCover | 20% | 12/14 (+1.22) | 9/10 (+1.30) | 12/14 (+1.08) | 3/14 (-0.26) |
| CIFAR-100 SimCLR | ProbCover | 30% | 11/14 (+0.33) | 8/10 (+0.35) | 11/14 (+0.22) | 1/14 (-1.28) |
| CIFAR-100 SimCLR | ProbCover | 40% | 11/14 (+0.50) | 9/10 (+0.61) | 11/14 (+0.48) | 4/14 (-0.75) |
| CIFAR-100 SimCLR | ProbCover | 50% | 4/14 (-0.72) | 4/10 (-0.67) | 4/14 (-0.72) | 0/14 (-2.90) |

[Protocol and hypotheses](PROTOCOL.md) · [All matched comparisons](paired.csv) · [Matched radius checks](radius_pairs.csv) · [Frozen rule and both parents](transfer_check.csv) · [Classifier refits](fresh_pairs.csv) · [Independent acquisition seeds](replica_pairs.csv)
