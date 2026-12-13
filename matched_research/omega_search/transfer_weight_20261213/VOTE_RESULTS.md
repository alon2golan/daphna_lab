# Does the gain survive the published U-Herding control?

Every comparison uses the original 300-epoch evaluation MLP, ordinary labeled images and the same annotation vector within each pair. The first 100 labeled images are identical within a parent. Each cell gives strict wins / budgets and mean change in percentage points. Nested budgets share selected images. These counts are descriptive.

The primary three references are MaxHerding, classifier U-Herding on the full pool, and ProbCover with radius 0.65 on both CIFAR-100 encoders or 0.85 on ImageNet50. Those radii were selected using clean test accuracy. The fourth is the authors' sampled adaptive U-Herding. The comparison remains exploratory.

## Fresh seeds 1 and 2

Each seed retrains the acquisition and evaluation classifiers. For published U-Herding each also draws its own candidate stream, including the cold start. The strongest reference is determined at every seed and budget before averaging the gains across the two seeds. A row needs all 14 budgets on both seeds. CIFAR-100N uses the fixed official human vector and the original clean test targets.

### Clean labels

| Bank | Parent | Weight | vs parent | vs published U | vs best of 3 | vs best of 4 |
|---|---|---|---|---|---|---|
| CIFAR-100 BYOL | MaxHerding | Shared prototype regret | 13/14 (+1.39) | 13/14 (+1.08) | 0/14 (-1.58) | 0/14 (-1.58) |
| CIFAR-100 BYOL | MaxHerding | Prototype regret | 13/14 (+1.51) | 12/14 (+1.21) | 2/14 (-1.46) | 2/14 (-1.46) |
| CIFAR-100 BYOL | ProbCover | Shared prototype regret | 13/14 (+0.76) | 14/14 (+3.42) | 13/14 (+0.76) | 13/14 (+0.76) |
| CIFAR-100 BYOL | ProbCover | Prototype regret | 12/14 (+0.52) | 14/14 (+3.18) | 12/14 (+0.52) | 12/14 (+0.52) |
| ImageNet50 BYOL | MaxHerding | Adjusted margin | 12/14 (+1.28) | 6/14 (+0.09) | 7/14 (-0.01) | 3/14 (-0.27) |
| ImageNet50 BYOL | MaxHerding | Shared prototype regret | 10/14 (+1.08) | 9/14 (-0.12) | 7/14 (-0.22) | 6/14 (-0.48) |
| ImageNet50 BYOL | MaxHerding | Prototype regret | 12/14 (+1.60) | 10/14 (+0.40) | 11/14 (+0.30) | 8/14 (+0.04) |
| ImageNet50 BYOL | ProbCover | Shared prototype regret | 12/14 (+0.85) | 6/14 (-0.20) | 4/14 (-0.30) | 1/14 (-0.56) |
| ImageNet50 BYOL | ProbCover | Shared adjusted margin | 12/14 (+0.92) | 4/14 (-0.12) | 2/14 (-0.22) | 2/14 (-0.48) |
| ImageNet50 BYOL | ProbCover | Prototype regret | 12/14 (+1.05) | 7/14 (+0.01) | 7/14 (-0.09) | 3/14 (-0.35) |
| ImageNet50 BYOL | Released U-Herding | Adjusted margin | 8/14 (+0.21) | 8/14 (+0.21) | 12/14 (+0.11) | 8/14 (-0.15) |
| ImageNet50 BYOL | Released U-Herding | Adjusted Gini | 6/14 (-0.06) | 6/14 (-0.06) | 7/14 (-0.16) | 2/14 (-0.43) |
| ImageNet50 BYOL | Released U-Herding | Leader versus rest | 4/14 (-0.26) | 4/14 (-0.26) | 3/14 (-0.36) | 1/14 (-0.62) |
| CIFAR-100 SimCLR | MaxHerding | Shared prototype regret | 13/14 (+1.28) | 14/14 (+1.69) | 12/14 (+0.54) | 12/14 (+0.54) |
| CIFAR-100 SimCLR | MaxHerding | Prototype regret | 13/14 (+0.75) | 13/14 (+1.17) | 10/14 (+0.02) | 10/14 (+0.02) |
| CIFAR-100 SimCLR | ProbCover | Shared prototype regret | 13/14 (+0.85) | 14/14 (+1.88) | 13/14 (+0.74) | 13/14 (+0.74) |
| CIFAR-100 SimCLR | ProbCover | Prototype regret | 11/14 (+0.26) | 14/14 (+1.29) | 10/14 (+0.15) | 10/14 (+0.15) |


### CIFAR-100N

| Bank | Parent | Weight | vs parent | vs published U | vs best of 3 | vs best of 4 |
|---|---|---|---|---|---|---|
| CIFAR-100 BYOL | MaxHerding | Shared prototype regret | 10/14 (+0.35) | 7/14 (+0.17) | 2/14 (-1.40) | 2/14 (-1.42) |
| CIFAR-100 BYOL | MaxHerding | Prototype regret | 13/14 (+1.32) | 10/14 (+1.14) | 7/14 (-0.43) | 7/14 (-0.45) |
| CIFAR-100 BYOL | ProbCover | Shared prototype regret | 12/14 (+1.66) | 14/14 (+2.63) | 12/14 (+1.07) | 12/14 (+1.05) |
| CIFAR-100 BYOL | ProbCover | Prototype regret | 12/14 (+1.06) | 14/14 (+2.04) | 12/14 (+0.47) | 12/14 (+0.45) |
| CIFAR-100 SimCLR | MaxHerding | Shared prototype regret | 13/14 (+1.16) | 13/14 (+2.26) | 12/14 (+0.59) | 12/14 (+0.52) |
| CIFAR-100 SimCLR | MaxHerding | Prototype regret | 13/14 (+1.17) | 13/14 (+2.26) | 13/14 (+0.59) | 11/14 (+0.52) |
| CIFAR-100 SimCLR | ProbCover | Shared prototype regret | 13/14 (+0.95) | 14/14 (+1.40) | 4/14 (-0.27) | 3/14 (-0.34) |
| CIFAR-100 SimCLR | ProbCover | Prototype regret | 13/14 (+1.29) | 14/14 (+1.75) | 5/14 (+0.08) | 5/14 (+0.01) |


| Bank | Parent | Weight | vs parent 1 | vs parent 2 | vs best of 4 on 1 | vs best of 4 on 2 |
|---|---|---|---|---|---|---|
| CIFAR-100 BYOL | MaxHerding | Shared prototype regret | 13/14 (+1.36) | 13/14 (+1.42) | 0/14 (-1.68) | 0/14 (-1.49) |
| CIFAR-100 BYOL | MaxHerding | Prototype regret | 13/14 (+1.61) | 13/14 (+1.41) | 2/14 (-1.42) | 1/14 (-1.49) |
| CIFAR-100 BYOL | ProbCover | Shared prototype regret | 13/14 (+0.87) | 12/14 (+0.65) | 13/14 (+0.87) | 12/14 (+0.65) |
| CIFAR-100 BYOL | ProbCover | Prototype regret | 11/14 (+0.47) | 13/14 (+0.56) | 11/14 (+0.47) | 13/14 (+0.56) |
| ImageNet50 BYOL | MaxHerding | Adjusted margin | 11/14 (+1.13) | 12/14 (+1.44) | 2/14 (-0.51) | 7/14 (-0.03) |
| ImageNet50 BYOL | MaxHerding | Shared prototype regret | 9/14 (+0.83) | 10/14 (+1.33) | 1/14 (-0.81) | 6/14 (-0.15) |
| ImageNet50 BYOL | MaxHerding | Prototype regret | 12/14 (+1.59) | 12/14 (+1.60) | 7/14 (-0.05) | 10/14 (+0.13) |
| ImageNet50 BYOL | ProbCover | Shared prototype regret | 12/14 (+0.73) | 12/14 (+0.97) | 2/14 (-0.65) | 3/14 (-0.47) |
| ImageNet50 BYOL | ProbCover | Shared adjusted margin | 11/14 (+0.82) | 12/14 (+1.03) | 3/14 (-0.56) | 4/14 (-0.41) |
| ImageNet50 BYOL | ProbCover | Prototype regret | 12/14 (+1.05) | 12/14 (+1.06) | 5/14 (-0.33) | 5/14 (-0.37) |
| ImageNet50 BYOL | Released U-Herding | Adjusted margin | 9/14 (+0.38) | 6/14 (+0.05) | 8/14 (-0.27) | 6/14 (-0.03) |
| ImageNet50 BYOL | Released U-Herding | Adjusted Gini | 7/14 (-0.03) | 6/14 (-0.09) | 3/14 (-0.69) | 6/14 (-0.17) |
| ImageNet50 BYOL | Released U-Herding | Leader versus rest | 5/14 (-0.18) | 3/14 (-0.33) | 2/14 (-0.83) | 2/14 (-0.41) |
| CIFAR-100 SimCLR | MaxHerding | Shared prototype regret | 13/14 (+1.40) | 13/14 (+1.15) | 12/14 (+0.71) | 12/14 (+0.38) |
| CIFAR-100 SimCLR | MaxHerding | Prototype regret | 13/14 (+0.60) | 12/14 (+0.91) | 7/14 (-0.09) | 9/14 (+0.13) |
| CIFAR-100 SimCLR | ProbCover | Shared prototype regret | 12/14 (+0.86) | 13/14 (+0.84) | 12/14 (+0.73) | 13/14 (+0.75) |
| CIFAR-100 SimCLR | ProbCover | Prototype regret | 8/14 (+0.10) | 12/14 (+0.43) | 6/14 (-0.03) | 11/14 (+0.33) |

### What does the multiclass correction add on ImageNet50?
Keep the released sampling rule, candidate streams, batch sizes, classifier and evaluation fixed. Compare leader versus rest to the same parent's two-class alternatives.

| Comparison | Seed 1 | Seed 2 | Mean by budget |
|---|---|---|---|
| vs adjusted margin | 3/14 (-0.56) | 2/14 (-0.38) | 2/14 (-0.47) |
| vs adjusted Gini | 5/14 (-0.14) | 3/14 (-0.25) | 2/14 (-0.19) |

## Pilot results with seed 0

107 of 107 planned four-budget pilot curves have all four MLP measurements. The main table includes existing controls. The wider panel adds the archived radius, the purity radius, TypiClust and both NPC controls. Both NPC controls keep their own original training code. All 14 measured budgets are required for this table.

| Bank | Parent | Weight | vs parent | vs published U | vs best of 3 | vs best of 4 | vs wider panel |
|---|---|---|---|---|---|---|---|
| CIFAR-100 BYOL | MaxHerding | Brier regret | 13/14 (+1.49) | 13/14 (+1.26) | 2/14 (-1.23) | 2/14 (-1.23) | 2/14 (-1.23) |
| CIFAR-100 BYOL | MaxHerding | Shared prototype regret | 13/14 (+1.17) | 12/14 (+0.95) | 1/14 (-1.54) | 1/14 (-1.54) | 1/14 (-1.54) |
| CIFAR-100 BYOL | MaxHerding | Distinct-neighbor Brier regret | 13/14 (+1.90) | 13/14 (+1.68) | 5/14 (-0.81) | 5/14 (-0.81) | 5/14 (-0.81) |
| CIFAR-100 BYOL | MaxHerding | Adjusted Gini | 10/14 (+0.44) | 11/14 (+0.21) | 0/14 (-2.27) | 0/14 (-2.27) | 0/14 (-2.27) |
| CIFAR-100 BYOL | MaxHerding | Shared adjusted margin | 11/14 (+0.98) | 11/14 (+0.75) | 0/14 (-1.74) | 0/14 (-1.74) | 0/14 (-1.74) |
| CIFAR-100 BYOL | MaxHerding | Prototype regret | 12/14 (+1.25) | 12/14 (+1.02) | 3/14 (-1.46) | 3/14 (-1.46) | 3/14 (-1.46) |
| CIFAR-100 BYOL | MaxHerding | Leader versus rest | 8/14 (+0.29) | 9/14 (+0.06) | 0/14 (-2.42) | 0/14 (-2.42) | 0/14 (-2.42) |
| CIFAR-100 BYOL | ProbCover | Shared prototype regret | 13/14 (+0.68) | 14/14 (+3.16) | 13/14 (+0.68) | 13/14 (+0.68) | 13/14 (+0.68) |
| CIFAR-100 BYOL | ProbCover | Adjusted Gini | 6/14 (-0.04) | 14/14 (+2.44) | 6/14 (-0.04) | 6/14 (-0.04) | 6/14 (-0.04) |
| CIFAR-100 BYOL | ProbCover | Shared adjusted margin | 9/14 (+0.10) | 14/14 (+2.58) | 9/14 (+0.10) | 9/14 (+0.10) | 9/14 (+0.10) |
| CIFAR-100 BYOL | ProbCover | Prototype regret | 13/14 (+0.83) | 14/14 (+3.32) | 13/14 (+0.83) | 13/14 (+0.83) | 13/14 (+0.83) |
| CIFAR-100 BYOL | ProbCover | Total disagreement | 10/14 (+0.24) | 14/14 (+2.73) | 10/14 (+0.24) | 10/14 (+0.24) | 10/14 (+0.24) |
| ImageNet50 BYOL | MaxHerding | Adjusted margin | 13/14 (+1.75) | 9/14 (+0.04) | 12/14 (+0.61) | 9/14 (+0.03) | 9/14 (+0.03) |
| ImageNet50 BYOL | MaxHerding | Multiclass excess Gini | 12/14 (+1.29) | 3/14 (-0.42) | 9/14 (+0.15) | 3/14 (-0.43) | 3/14 (-0.43) |
| ImageNet50 BYOL | MaxHerding | Brier regret | 12/14 (+1.43) | 8/14 (-0.27) | 10/14 (+0.30) | 8/14 (-0.29) | 8/14 (-0.29) |
| ImageNet50 BYOL | MaxHerding | Conditional regret | 12/14 (+1.40) | 7/14 (-0.31) | 9/14 (+0.27) | 7/14 (-0.32) | 7/14 (-0.32) |
| ImageNet50 BYOL | MaxHerding | Shared prototype regret | 10/14 (+1.19) | 6/14 (-0.52) | 9/14 (+0.05) | 6/14 (-0.53) | 6/14 (-0.53) |
| ImageNet50 BYOL | MaxHerding | Separate classifier draws | 11/14 (+1.49) | 6/14 (-0.22) | 9/14 (+0.36) | 6/14 (-0.23) | 6/14 (-0.23) |
| ImageNet50 BYOL | MaxHerding | Leader versus runner-up | 12/14 (+1.35) | 7/14 (-0.36) | 8/14 (+0.22) | 7/14 (-0.37) | 7/14 (-0.37) |
| ImageNet50 BYOL | MaxHerding | Adjusted Gini | 12/14 (+1.56) | 8/14 (-0.15) | 11/14 (+0.43) | 8/14 (-0.16) | 8/14 (-0.16) |
| ImageNet50 BYOL | MaxHerding | Adjusted margin × hit probability | 12/14 (+1.03) | 4/14 (-0.68) | 7/14 (-0.10) | 4/14 (-0.69) | 4/14 (-0.69) |
| ImageNet50 BYOL | MaxHerding | Shared adjusted margin | 12/14 (+1.18) | 4/14 (-0.53) | 8/14 (+0.05) | 4/14 (-0.54) | 4/14 (-0.54) |
| ImageNet50 BYOL | MaxHerding | Pooled margin | 13/14 (+1.60) | 8/14 (-0.11) | 13/14 (+0.47) | 8/14 (-0.12) | 8/14 (-0.12) |
| ImageNet50 BYOL | MaxHerding | Pooled leader probability | 13/14 (+1.63) | 7/14 (-0.08) | 12/14 (+0.50) | 7/14 (-0.09) | 7/14 (-0.09) |
| ImageNet50 BYOL | MaxHerding | Adjusted margin × miss probability | 13/14 (+1.30) | 3/14 (-0.41) | 6/14 (+0.17) | 3/14 (-0.42) | 3/14 (-0.42) |
| ImageNet50 BYOL | MaxHerding | Pair disagreement | 13/14 (+1.44) | 5/14 (-0.27) | 8/14 (+0.31) | 5/14 (-0.28) | 5/14 (-0.28) |
| ImageNet50 BYOL | MaxHerding | Leader versus rest without adjustment | 11/14 (+1.32) | 7/14 (-0.39) | 10/14 (+0.19) | 6/14 (-0.40) | 6/14 (-0.40) |
| ImageNet50 BYOL | MaxHerding | Prototype regret | 13/14 (+1.30) | 4/14 (-0.41) | 7/14 (+0.17) | 4/14 (-0.42) | 4/14 (-0.42) |
| ImageNet50 BYOL | MaxHerding | Leader versus rest | 13/14 (+1.45) | 4/14 (-0.26) | 10/14 (+0.31) | 4/14 (-0.27) | 4/14 (-0.27) |
| ImageNet50 BYOL | MaxHerding | Ordinary Gini | 13/14 (+1.30) | 5/14 (-0.41) | 8/14 (+0.17) | 5/14 (-0.42) | 5/14 (-0.42) |
| ImageNet50 BYOL | ProbCover | Adjusted margin | 13/14 (+1.07) | 3/14 (-0.40) | 7/14 (+0.18) | 3/14 (-0.41) | 3/14 (-0.41) |
| ImageNet50 BYOL | ProbCover | Multiclass excess Gini | 10/14 (+0.72) | 1/14 (-0.75) | 4/14 (-0.17) | 1/14 (-0.76) | 1/14 (-0.76) |
| ImageNet50 BYOL | ProbCover | Conditional regret | 12/14 (+0.74) | 2/14 (-0.73) | 5/14 (-0.16) | 2/14 (-0.75) | 2/14 (-0.75) |
| ImageNet50 BYOL | ProbCover | Shared prototype regret | 11/14 (+0.76) | 3/14 (-0.71) | 5/14 (-0.13) | 3/14 (-0.72) | 3/14 (-0.72) |
| ImageNet50 BYOL | ProbCover | Distinct-neighbor Brier regret | 10/14 (+0.43) | 3/14 (-1.04) | 5/14 (-0.46) | 3/14 (-1.05) | 3/14 (-1.05) |
| ImageNet50 BYOL | ProbCover | Adjusted Gini | 10/14 (+0.83) | 2/14 (-0.64) | 5/14 (-0.06) | 2/14 (-0.65) | 2/14 (-0.65) |
| ImageNet50 BYOL | ProbCover | Shared adjusted margin | 13/14 (+1.06) | 2/14 (-0.41) | 5/14 (+0.16) | 2/14 (-0.43) | 2/14 (-0.43) |
| ImageNet50 BYOL | ProbCover | Pooled margin | 11/14 (+0.78) | 1/14 (-0.69) | 3/14 (-0.12) | 0/14 (-0.71) | 0/14 (-0.71) |
| ImageNet50 BYOL | ProbCover | Pooled leader probability | 12/14 (+0.83) | 2/14 (-0.65) | 6/14 (-0.07) | 2/14 (-0.66) | 2/14 (-0.66) |
| ImageNet50 BYOL | ProbCover | Adjusted margin × miss probability | 10/14 (+0.55) | 0/14 (-0.93) | 1/14 (-0.35) | 0/14 (-0.94) | 0/14 (-0.94) |
| ImageNet50 BYOL | ProbCover | Pair disagreement | 11/14 (+0.94) | 4/14 (-0.53) | 8/14 (+0.05) | 4/14 (-0.54) | 4/14 (-0.54) |
| ImageNet50 BYOL | ProbCover | Leader versus rest without adjustment | 9/14 (+0.29) | 1/14 (-1.18) | 2/14 (-0.61) | 1/14 (-1.19) | 1/14 (-1.19) |
| ImageNet50 BYOL | ProbCover | Prototype regret | 13/14 (+1.32) | 6/14 (-0.15) | 10/14 (+0.42) | 6/14 (-0.17) | 6/14 (-0.17) |
| ImageNet50 BYOL | ProbCover | Leader versus rest | 12/14 (+0.77) | 1/14 (-0.70) | 5/14 (-0.12) | 1/14 (-0.71) | 1/14 (-0.71) |
| ImageNet50 BYOL | ProbCover | Ordinary Gini | 10/14 (+0.93) | 2/14 (-0.54) | 7/14 (+0.04) | 1/14 (-0.55) | 1/14 (-0.55) |
| ImageNet50 BYOL | ProbCover | Total disagreement | 11/14 (+0.68) | 2/14 (-0.79) | 5/14 (-0.21) | 2/14 (-0.80) | 2/14 (-0.80) |
| ImageNet50 BYOL | Released U-Herding | Adjusted margin | 9/14 (+0.03) | 9/14 (+0.03) | 11/14 (+0.61) | 9/14 (+0.02) | 9/14 (+0.02) |
| ImageNet50 BYOL | Released U-Herding | Adjusted Gini | 10/14 (+0.27) | 10/14 (+0.27) | 14/14 (+0.85) | 10/14 (+0.26) | 10/14 (+0.26) |
| ImageNet50 BYOL | Released U-Herding | Pooled leader probability | 9/14 (+0.23) | 9/14 (+0.23) | 11/14 (+0.81) | 9/14 (+0.22) | 9/14 (+0.22) |
| ImageNet50 BYOL | Released U-Herding | Pair disagreement | 6/14 (-0.06) | 6/14 (-0.06) | 13/14 (+0.52) | 6/14 (-0.07) | 6/14 (-0.07) |
| ImageNet50 BYOL | Released U-Herding | Leader versus rest | 9/14 (+0.42) | 9/14 (+0.42) | 14/14 (+1.00) | 9/14 (+0.41) | 9/14 (+0.41) |
| CIFAR-100 SimCLR | MaxHerding | Brier regret | 12/14 (+0.81) | 12/14 (+1.07) | 9/14 (+0.08) | 9/14 (-0.03) | 9/14 (-0.03) |
| CIFAR-100 SimCLR | MaxHerding | Shared prototype regret | 13/14 (+1.08) | 12/14 (+1.35) | 11/14 (+0.35) | 11/14 (+0.24) | 11/14 (+0.24) |
| CIFAR-100 SimCLR | MaxHerding | Adjusted Gini | 6/14 (-0.06) | 8/14 (+0.21) | 1/14 (-0.79) | 1/14 (-0.90) | 1/14 (-0.90) |
| CIFAR-100 SimCLR | MaxHerding | Shared adjusted margin | 13/14 (+1.46) | 12/14 (+1.72) | 12/14 (+0.72) | 12/14 (+0.61) | 12/14 (+0.61) |
| CIFAR-100 SimCLR | MaxHerding | Prototype regret | 13/14 (+0.98) | 12/14 (+1.25) | 10/14 (+0.25) | 10/14 (+0.14) | 10/14 (+0.14) |
| CIFAR-100 SimCLR | ProbCover | Shared prototype regret | 13/14 (+0.94) | 12/14 (+1.86) | 13/14 (+0.86) | 11/14 (+0.75) | 11/14 (+0.75) |
| CIFAR-100 SimCLR | ProbCover | Adjusted Gini | 11/14 (+0.23) | 12/14 (+1.15) | 11/14 (+0.16) | 10/14 (+0.05) | 10/14 (+0.05) |
| CIFAR-100 SimCLR | ProbCover | Shared adjusted margin | 13/14 (+1.16) | 14/14 (+2.08) | 13/14 (+1.08) | 13/14 (+0.97) | 13/14 (+0.97) |
| CIFAR-100 SimCLR | ProbCover | Prototype regret | 9/14 (+0.11) | 11/14 (+1.04) | 9/14 (+0.04) | 7/14 (-0.07) | 7/14 (-0.07) |
| CIFAR-100 SimCLR | ProbCover | Total disagreement | 9/14 (+0.31) | 11/14 (+1.23) | 9/14 (+0.24) | 8/14 (+0.13) | 8/14 (+0.13) |

## Can a random batch improve this target?

Each row uses only the budgets measured with and without the probability factor. The adjusted margin column isolates its effect. The other comparisons use the same budgets.

| Bank | Parent | Weight | vs adjusted margin | vs parent | vs best of 3 | vs best of 4 |
|---|---|---|---|---|---|---|
| ImageNet50 BYOL | MaxHerding | Adjusted margin × hit probability | 4/14 (-0.72) | 12/14 (+1.03) | 7/14 (-0.10) | 4/14 (-0.69) |
| ImageNet50 BYOL | MaxHerding | Adjusted margin × miss probability | 2/14 (-0.45) | 13/14 (+1.30) | 6/14 (+0.17) | 3/14 (-0.42) |
| ImageNet50 BYOL | ProbCover | Adjusted margin × hit probability | 0/4 (-1.06) | 1/4 (+0.19) | 0/4 (-1.02) | 0/4 (-1.67) |
| ImageNet50 BYOL | ProbCover | Adjusted margin × miss probability | 2/14 (-0.53) | 10/14 (+0.55) | 1/14 (-0.35) | 0/14 (-0.94) |
| ImageNet50 BYOL | Released U-Herding | Adjusted margin × hit probability | 1/4 (-0.29) | 1/4 (-0.13) | 2/4 (+0.52) | 1/4 (-0.13) |
| ImageNet50 BYOL | Released U-Herding | Adjusted margin × miss probability | 0/4 (-1.29) | 0/4 (-1.13) | 1/4 (-0.48) | 0/4 (-1.13) |

## Are the background and the other classes useful?

The first comparison isolates one change to leader versus rest. A positive number favors removing that component. Only common budgets count.

| Bank | Parent | Weight | vs leader versus rest | vs parent | vs best of 3 | vs best of 4 |
|---|---|---|---|---|---|---|
| ImageNet50 BYOL | MaxHerding | Leader versus runner-up | 3/14 (-0.09) | 12/14 (+1.35) | 8/14 (+0.22) | 7/14 (-0.37) |
| ImageNet50 BYOL | MaxHerding | Leader versus rest without adjustment | 5/14 (-0.13) | 11/14 (+1.32) | 10/14 (+0.19) | 6/14 (-0.40) |
| ImageNet50 BYOL | ProbCover | Leader versus runner-up | 0/4 (-0.56) | 2/4 (+0.43) | 0/4 (-0.78) | 0/4 (-1.43) |
| ImageNet50 BYOL | ProbCover | Leader versus rest without adjustment | 4/14 (-0.48) | 9/14 (+0.29) | 2/14 (-0.61) | 1/14 (-1.19) |
| ImageNet50 BYOL | Released U-Herding | Leader versus runner-up | 0/4 (-1.39) | 0/4 (-1.31) | 1/4 (-0.66) | 0/4 (-1.31) |
| ImageNet50 BYOL | Released U-Herding | Leader versus rest without adjustment | 2/4 (-0.16) | 2/4 (-0.08) | 3/4 (+0.57) | 2/4 (-0.08) |

## Do separate classifier draws help?

Only budgets with measurements for all listed methods appear in a row.

| Bank | Parent | Condition | vs pooled margin | vs pooled leader | vs parent | vs best of 4 |
|---|---|---|---|---|---|---|
| ImageNet50 BYOL | MaxHerding | clean | 5/14 (-0.11) | 6/14 (-0.14) | 11/14 (+1.49) | 6/14 (-0.23) |
| ImageNet50 BYOL | ProbCover | clean | 0/4 (-0.67) | 1/4 (-0.80) | 2/4 (+0.47) | 0/4 (-1.39) |
| ImageNet50 BYOL | Released U-Herding | clean | 0/4 (-1.91) | 0/4 (-2.32) | 0/4 (-2.05) | 0/4 (-2.05) |

## Does excluding self-pairs help?

Only budgets with measurements for all listed methods appear in a row.

| Bank | Parent | Condition | vs prototype regret | vs Brier regret | vs parent | vs best of 4 |
|---|---|---|---|---|---|---|
| CIFAR-100 BYOL | MaxHerding | cifar100n | 8/14 (+0.28) | 11/14 (+0.50) | 13/14 (+1.30) | 7/14 (-0.42) |
| CIFAR-100 BYOL | MaxHerding | clean | 13/14 (+0.66) | 11/14 (+0.42) | 13/14 (+1.90) | 5/14 (-0.81) |
| CIFAR-100 BYOL | ProbCover | cifar100n | 2/4 (+0.49) | 3/4 (+0.53) | 3/4 (+2.05) | 3/4 (+1.20) |
| CIFAR-100 BYOL | ProbCover | clean | 0/4 (-0.47) | 1/4 (-0.01) | 2/4 (+0.01) | 2/4 (+0.01) |
| ImageNet50 BYOL | MaxHerding | clean | 1/4 (-0.32) | 0/4 (-0.38) | 2/4 (+0.69) | 0/4 (-0.92) |
| ImageNet50 BYOL | ProbCover | clean | 1/4 (-0.76) | 3/4 (+0.27) | 3/4 (+0.72) | 1/4 (-1.14) |
| ImageNet50 BYOL | Released U-Herding | clean | 0/4 (-1.38) | 1/4 (-0.67) | 0/4 (-2.49) | 0/4 (-2.49) |
| CIFAR-100 SimCLR | MaxHerding | cifar100n | 1/4 (-0.46) | 0/4 (-0.41) | 2/4 (-0.03) | 1/4 (-0.98) |
| CIFAR-100 SimCLR | MaxHerding | clean | 0/4 (-0.30) | 1/4 (-0.25) | 2/4 (+0.37) | 1/4 (-0.53) |
| CIFAR-100 SimCLR | ProbCover | cifar100n | 3/4 (+0.62) | 1/4 (-0.08) | 3/4 (+0.78) | 1/4 (+0.09) |
| CIFAR-100 SimCLR | ProbCover | clean | 0/4 (-0.36) | 2/4 (+0.39) | 1/4 (-0.24) | 1/4 (-0.35) |

## Clean labels at 100, 400, 800 and 1,400

All differences below use only the four original budgets. The last column counts measured budgets including any later extensions. Each component comparison uses the same selector. A dash means no comparable measurements.

| Bank | Parent | Weight | vs parent | vs best of 3 | vs best of 4 | vs regret | vs adjusted Gini | Measured |
|---|---|---|---|---|---|---|---|---|
| CIFAR-100 BYOL | MaxHerding | Brier regret | 3/4 (+1.70) | 1/4 (-1.21) | 1/4 (-1.21) | 3/4 (+0.44) | 3/4 (+1.03) | 14 |
| CIFAR-100 BYOL | ProbCover | Brier regret | 1/4 (+0.02) | 1/4 (+0.02) | 1/4 (+0.02) | 0/4 (-0.46) | 0/4 (-0.16) | 4 |
| CIFAR-100 BYOL | MaxHerding | Conditional regret | 2/4 (+0.47) | 0/4 (-2.44) | 0/4 (-2.44) | 0/4 (-0.80) | 0/4 (-0.20) | 4 |
| CIFAR-100 BYOL | ProbCover | Conditional regret | 3/4 (+0.37) | 3/4 (+0.37) | 3/4 (+0.37) | 1/4 (-0.11) | 1/4 (+0.20) | 4 |
| CIFAR-100 BYOL | Released U-Herding | Conditional regret | 1/4 (-0.93) | 0/4 (-3.42) | 0/4 (-3.42) | 3/4 (+0.41) | 1/4 (-0.82) | 4 |
| CIFAR-100 BYOL | MaxHerding | Distinct-neighbor Brier regret | 3/4 (+2.04) | 1/4 (-0.87) | 1/4 (-0.87) | 3/4 (+0.78) | 3/4 (+1.37) | 14 |
| CIFAR-100 BYOL | ProbCover | Distinct-neighbor Brier regret | 2/4 (+0.01) | 2/4 (+0.01) | 2/4 (+0.01) | 0/4 (-0.47) | 0/4 (-0.17) | 4 |
| CIFAR-100 BYOL | MaxHerding | Pair disagreement | 3/4 (+0.49) | 0/4 (-2.42) | 0/4 (-2.42) | 0/4 (-0.77) | 1/4 (-0.18) | 4 |
| CIFAR-100 BYOL | ProbCover | Pair disagreement | 3/4 (+0.26) | 3/4 (+0.26) | 3/4 (+0.26) | 1/4 (-0.22) | 1/4 (+0.09) | 4 |
| CIFAR-100 BYOL | Released U-Herding | Pair disagreement | 0/4 (-0.63) | 0/4 (-3.12) | 0/4 (-3.12) | 2/4 (+0.71) | 0/4 (-0.52) | 4 |
| CIFAR-100 BYOL | Released U-Herding | Prototype regret | 0/4 (-1.34) | 0/4 (-3.83) | 0/4 (-3.83) | 0/4 (+0.00) | 1/4 (-1.24) | 4 |
| CIFAR-100 BYOL | MaxHerding | Leader versus rest | 3/4 (+0.66) | 0/4 (-2.24) | 0/4 (-2.24) | 0/4 (-0.60) | 1/4 (-0.01) | 14 |
| CIFAR-100 BYOL | ProbCover | Leader versus rest | 3/4 (+0.40) | 3/4 (+0.40) | 3/4 (+0.40) | 1/4 (-0.08) | 3/4 (+0.22) | 4 |
| CIFAR-100 BYOL | Released U-Herding | Leader versus rest | 1/4 (-0.40) | 0/4 (-2.90) | 0/4 (-2.90) | 2/4 (+0.94) | 0/4 (-0.30) | 4 |
| CIFAR-100 BYOL | Released U-Herding | Total disagreement | 1/4 (-0.62) | 0/4 (-3.11) | 0/4 (-3.11) | 3/4 (+0.72) | 1/4 (-0.52) | 4 |
| ImageNet50 BYOL | ProbCover | Adjusted margin | 3/4 (+1.25) | 1/4 (+0.04) | 1/4 (-0.61) | 2/4 (-0.23) | 2/4 (+0.03) | 14 |
| ImageNet50 BYOL | MaxHerding | Multiclass excess Gini | 3/4 (+1.31) | 3/4 (+0.35) | 1/4 (-0.30) | 2/4 (+0.30) | 1/4 (-0.06) | 14 |
| ImageNet50 BYOL | ProbCover | Multiclass excess Gini | 3/4 (+0.97) | 0/4 (-0.24) | 0/4 (-0.89) | 0/4 (-0.51) | 1/4 (-0.25) | 14 |
| ImageNet50 BYOL | Released U-Herding | Multiclass excess Gini | 0/4 (-0.68) | 1/4 (-0.03) | 0/4 (-0.68) | 2/4 (+0.43) | 0/4 (-1.24) | 4 |
| ImageNet50 BYOL | MaxHerding | Brier regret | 3/4 (+1.07) | 2/4 (+0.11) | 2/4 (-0.54) | 2/4 (+0.06) | 0/4 (-0.30) | 14 |
| ImageNet50 BYOL | ProbCover | Brier regret | 2/4 (+0.45) | 1/4 (-0.76) | 0/4 (-1.41) | 1/4 (-1.03) | 0/4 (-0.77) | 4 |
| ImageNet50 BYOL | Released U-Herding | Brier regret | 0/4 (-1.82) | 1/4 (-1.17) | 0/4 (-1.82) | 1/4 (-0.71) | 0/4 (-2.38) | 4 |
| ImageNet50 BYOL | MaxHerding | Conditional regret | 3/4 (+1.27) | 3/4 (+0.31) | 3/4 (-0.34) | 3/4 (+0.26) | 1/4 (-0.10) | 14 |
| ImageNet50 BYOL | ProbCover | Conditional regret | 3/4 (+1.10) | 1/4 (-0.11) | 1/4 (-0.76) | 1/4 (-0.38) | 2/4 (-0.12) | 14 |
| ImageNet50 BYOL | Released U-Herding | Conditional regret | 2/4 (-0.02) | 3/4 (+0.63) | 2/4 (-0.02) | 3/4 (+1.09) | 0/4 (-0.58) | 4 |
| ImageNet50 BYOL | MaxHerding | Separate classifier draws | 3/4 (+1.10) | 1/4 (+0.14) | 1/4 (-0.51) | 2/4 (+0.09) | 1/4 (-0.27) | 14 |
| ImageNet50 BYOL | ProbCover | Separate classifier draws | 2/4 (+0.47) | 0/4 (-0.74) | 0/4 (-1.39) | 0/4 (-1.01) | 0/4 (-0.75) | 4 |
| ImageNet50 BYOL | Released U-Herding | Separate classifier draws | 0/4 (-2.05) | 1/4 (-1.40) | 0/4 (-2.05) | 0/4 (-0.94) | 0/4 (-2.61) | 4 |
| ImageNet50 BYOL | MaxHerding | Distinct-neighbor Brier regret | 2/4 (+0.69) | 2/4 (-0.27) | 0/4 (-0.92) | 1/4 (-0.32) | 0/4 (-0.68) | 4 |
| ImageNet50 BYOL | ProbCover | Distinct-neighbor Brier regret | 3/4 (+0.72) | 1/4 (-0.49) | 1/4 (-1.14) | 1/4 (-0.76) | 1/4 (-0.50) | 14 |
| ImageNet50 BYOL | Released U-Herding | Distinct-neighbor Brier regret | 0/4 (-2.49) | 1/4 (-1.84) | 0/4 (-2.49) | 0/4 (-1.38) | 0/4 (-3.05) | 4 |
| ImageNet50 BYOL | MaxHerding | Leader versus runner-up | 3/4 (+1.20) | 2/4 (+0.24) | 2/4 (-0.41) | 2/4 (+0.19) | 0/4 (-0.17) | 14 |
| ImageNet50 BYOL | ProbCover | Leader versus runner-up | 2/4 (+0.43) | 0/4 (-0.78) | 0/4 (-1.43) | 0/4 (-1.05) | 1/4 (-0.79) | 4 |
| ImageNet50 BYOL | Released U-Herding | Leader versus runner-up | 0/4 (-1.31) | 1/4 (-0.66) | 0/4 (-1.31) | 0/4 (-0.20) | 0/4 (-1.87) | 4 |
| ImageNet50 BYOL | ProbCover | Adjusted Gini | 3/4 (+1.22) | 1/4 (+0.01) | 1/4 (-0.64) | 1/4 (-0.26) | 0/4 (+0.00) | 14 |
| ImageNet50 BYOL | MaxHerding | Adjusted margin × hit probability | 3/4 (+0.85) | 1/4 (-0.11) | 1/4 (-0.76) | 1/4 (-0.16) | 0/4 (-0.52) | 14 |
| ImageNet50 BYOL | ProbCover | Adjusted margin × hit probability | 1/4 (+0.19) | 0/4 (-1.02) | 0/4 (-1.67) | 0/4 (-1.29) | 0/4 (-1.03) | 4 |
| ImageNet50 BYOL | Released U-Herding | Adjusted margin × hit probability | 1/4 (-0.13) | 2/4 (+0.52) | 1/4 (-0.13) | 3/4 (+0.98) | 0/4 (-0.69) | 4 |
| ImageNet50 BYOL | MaxHerding | Pooled margin | 3/4 (+1.33) | 3/4 (+0.37) | 3/4 (-0.28) | 3/4 (+0.32) | 1/4 (-0.04) | 14 |
| ImageNet50 BYOL | ProbCover | Pooled margin | 3/4 (+1.14) | 0/4 (-0.07) | 0/4 (-0.72) | 1/4 (-0.34) | 1/4 (-0.08) | 14 |
| ImageNet50 BYOL | Released U-Herding | Pooled margin | 1/4 (-0.14) | 2/4 (+0.51) | 1/4 (-0.14) | 2/4 (+0.97) | 1/4 (-0.70) | 4 |
| ImageNet50 BYOL | MaxHerding | Pooled leader probability | 3/4 (+1.39) | 3/4 (+0.43) | 3/4 (-0.22) | 3/4 (+0.38) | 2/4 (+0.02) | 14 |
| ImageNet50 BYOL | ProbCover | Pooled leader probability | 3/4 (+1.27) | 2/4 (+0.06) | 1/4 (-0.59) | 1/4 (-0.21) | 2/4 (+0.05) | 14 |
| ImageNet50 BYOL | Released U-Herding | Pooled leader probability | 2/4 (+0.27) | 3/4 (+0.92) | 2/4 (+0.27) | 3/4 (+1.38) | 2/4 (-0.29) | 14 |
| ImageNet50 BYOL | MaxHerding | Adjusted margin × miss probability | 3/4 (+1.20) | 2/4 (+0.24) | 2/4 (-0.41) | 2/4 (+0.19) | 2/4 (-0.17) | 14 |
| ImageNet50 BYOL | ProbCover | Adjusted margin × miss probability | 3/4 (+0.93) | 0/4 (-0.28) | 0/4 (-0.93) | 1/4 (-0.55) | 0/4 (-0.29) | 14 |
| ImageNet50 BYOL | Released U-Herding | Adjusted margin × miss probability | 0/4 (-1.13) | 1/4 (-0.48) | 0/4 (-1.13) | 2/4 (-0.02) | 0/4 (-1.69) | 4 |
| ImageNet50 BYOL | MaxHerding | Pair disagreement | 3/4 (+1.37) | 3/4 (+0.41) | 3/4 (-0.24) | 3/4 (+0.36) | 1/4 (+0.00) | 14 |
| ImageNet50 BYOL | ProbCover | Pair disagreement | 3/4 (+1.19) | 2/4 (-0.02) | 0/4 (-0.67) | 1/4 (-0.29) | 1/4 (-0.03) | 14 |
| ImageNet50 BYOL | Released U-Herding | Pair disagreement | 1/4 (+0.09) | 4/4 (+0.74) | 1/4 (+0.09) | 3/4 (+1.20) | 0/4 (-0.47) | 14 |
| ImageNet50 BYOL | MaxHerding | Leader versus rest without adjustment | 3/4 (+1.22) | 3/4 (+0.26) | 2/4 (-0.39) | 2/4 (+0.21) | 1/4 (-0.15) | 14 |
| ImageNet50 BYOL | ProbCover | Leader versus rest without adjustment | 3/4 (+0.64) | 0/4 (-0.57) | 0/4 (-1.22) | 0/4 (-0.84) | 0/4 (-0.58) | 14 |
| ImageNet50 BYOL | Released U-Herding | Leader versus rest without adjustment | 2/4 (-0.08) | 3/4 (+0.57) | 2/4 (-0.08) | 3/4 (+1.03) | 0/4 (-0.64) | 4 |
| ImageNet50 BYOL | Released U-Herding | Prototype regret | 0/4 (-1.11) | 1/4 (-0.46) | 0/4 (-1.11) | 0/4 (+0.00) | 0/4 (-1.67) | 4 |
| ImageNet50 BYOL | MaxHerding | Leader versus rest | 3/4 (+1.16) | 2/4 (+0.20) | 1/4 (-0.45) | 2/4 (+0.15) | 1/4 (-0.21) | 14 |
| ImageNet50 BYOL | ProbCover | Leader versus rest | 3/4 (+0.99) | 2/4 (-0.22) | 0/4 (-0.87) | 1/4 (-0.49) | 1/4 (-0.23) | 14 |
| ImageNet50 BYOL | Released U-Herding | Leader versus rest | 1/4 (+0.08) | 4/4 (+0.73) | 1/4 (+0.08) | 3/4 (+1.19) | 0/4 (-0.48) | 14 |
| ImageNet50 BYOL | MaxHerding | Ordinary Gini | 3/4 (+0.96) | 1/4 (+0.00) | 1/4 (-0.65) | 1/4 (-0.05) | 0/4 (-0.41) | 14 |
| ImageNet50 BYOL | ProbCover | Ordinary Gini | 3/4 (+1.30) | 2/4 (+0.09) | 1/4 (-0.56) | 2/4 (-0.18) | 2/4 (+0.08) | 14 |
| ImageNet50 BYOL | Released U-Herding | Ordinary Gini | 0/4 (-0.11) | 3/4 (+0.54) | 0/4 (-0.11) | 3/4 (+1.00) | 0/4 (-0.67) | 4 |
| ImageNet50 BYOL | ProbCover | Total disagreement | 3/4 (+1.02) | 1/4 (-0.19) | 0/4 (-0.84) | 1/4 (-0.46) | 1/4 (-0.20) | 14 |
| ImageNet50 BYOL | Released U-Herding | Total disagreement | 0/4 (-0.66) | 1/4 (-0.01) | 0/4 (-0.66) | 2/4 (+0.45) | 0/4 (-1.22) | 4 |
| CIFAR-100 SimCLR | MaxHerding | Brier regret | 3/4 (+0.62) | 2/4 (-0.17) | 2/4 (-0.28) | 1/4 (-0.05) | 3/4 (+0.67) | 14 |
| CIFAR-100 SimCLR | ProbCover | Brier regret | 1/4 (-0.62) | 1/4 (-0.62) | 0/4 (-0.73) | 0/4 (-0.75) | 1/4 (-0.71) | 4 |
| CIFAR-100 SimCLR | MaxHerding | Conditional regret | 1/4 (-0.12) | 1/4 (-0.91) | 0/4 (-1.02) | 0/4 (-0.79) | 1/4 (-0.07) | 4 |
| CIFAR-100 SimCLR | ProbCover | Conditional regret | 3/4 (+0.47) | 3/4 (+0.47) | 3/4 (+0.36) | 2/4 (+0.34) | 2/4 (+0.38) | 4 |
| CIFAR-100 SimCLR | Released U-Herding | Conditional regret | 0/4 (-0.50) | 0/4 (-1.40) | 0/4 (-1.51) | 1/4 (-0.19) | 0/4 (-0.42) | 4 |
| CIFAR-100 SimCLR | MaxHerding | Distinct-neighbor Brier regret | 2/4 (+0.37) | 2/4 (-0.42) | 1/4 (-0.53) | 0/4 (-0.30) | 2/4 (+0.42) | 4 |
| CIFAR-100 SimCLR | ProbCover | Distinct-neighbor Brier regret | 1/4 (-0.24) | 1/4 (-0.24) | 1/4 (-0.35) | 0/4 (-0.36) | 1/4 (-0.32) | 4 |
| CIFAR-100 SimCLR | MaxHerding | Pair disagreement | 2/4 (+0.20) | 1/4 (-0.59) | 1/4 (-0.70) | 0/4 (-0.48) | 2/4 (+0.25) | 4 |
| CIFAR-100 SimCLR | ProbCover | Pair disagreement | 2/4 (+0.17) | 2/4 (+0.17) | 1/4 (+0.06) | 1/4 (+0.04) | 1/4 (+0.08) | 4 |
| CIFAR-100 SimCLR | Released U-Herding | Pair disagreement | 0/4 (-0.91) | 0/4 (-1.81) | 0/4 (-1.92) | 0/4 (-0.60) | 0/4 (-0.83) | 4 |
| CIFAR-100 SimCLR | Released U-Herding | Prototype regret | 1/4 (-0.31) | 0/4 (-1.21) | 0/4 (-1.32) | 0/4 (+0.00) | 1/4 (-0.23) | 4 |
| CIFAR-100 SimCLR | MaxHerding | Leader versus rest | 3/4 (+0.06) | 0/4 (-0.73) | 0/4 (-0.84) | 0/4 (-0.62) | 3/4 (+0.11) | 4 |
| CIFAR-100 SimCLR | ProbCover | Leader versus rest | 2/4 (+0.18) | 2/4 (+0.18) | 2/4 (+0.07) | 2/4 (+0.06) | 2/4 (+0.09) | 4 |
| CIFAR-100 SimCLR | Released U-Herding | Leader versus rest | 0/4 (-0.67) | 0/4 (-1.57) | 0/4 (-1.68) | 0/4 (-0.36) | 0/4 (-0.59) | 4 |
| CIFAR-100 SimCLR | Released U-Herding | Total disagreement | 2/4 (-0.12) | 0/4 (-1.02) | 0/4 (-1.13) | 2/4 (+0.19) | 1/4 (-0.05) | 4 |

## CIFAR-100N at 100, 400, 800 and 1,400

All differences below use only the four original budgets. The last column counts measured budgets including any later extensions. Each component comparison uses the same selector. A dash means no comparable measurements.

| Bank | Parent | Weight | vs parent | vs best of 3 | vs best of 4 | vs regret | vs adjusted Gini | Measured |
|---|---|---|---|---|---|---|---|---|
| CIFAR-100 BYOL | MaxHerding | Brier regret | 3/4 (+0.89) | 1/4 (-0.80) | 1/4 (-0.80) | 1/4 (+0.00) | 3/4 (+0.65) | 14 |
| CIFAR-100 BYOL | ProbCover | Brier regret | 3/4 (+1.52) | 3/4 (+0.66) | 3/4 (+0.66) | 2/4 (-0.04) | 3/4 (+0.90) | 4 |
| CIFAR-100 BYOL | MaxHerding | Conditional regret | 3/4 (+0.81) | 2/4 (-0.88) | 2/4 (-0.88) | 2/4 (-0.08) | 3/4 (+0.56) | 4 |
| CIFAR-100 BYOL | ProbCover | Conditional regret | 2/4 (+1.01) | 2/4 (+0.15) | 2/4 (+0.15) | 1/4 (-0.55) | 2/4 (+0.39) | 4 |
| CIFAR-100 BYOL | Released U-Herding | Conditional regret | 3/4 (+0.70) | 0/4 (-1.83) | 0/4 (-1.83) | 2/4 (+0.17) | 1/4 (-0.27) | 4 |
| CIFAR-100 BYOL | MaxHerding | Distinct-neighbor Brier regret | 3/4 (+0.99) | 2/4 (-0.70) | 2/4 (-0.70) | 2/4 (+0.11) | 3/4 (+0.75) | 14 |
| CIFAR-100 BYOL | ProbCover | Distinct-neighbor Brier regret | 3/4 (+2.05) | 3/4 (+1.20) | 3/4 (+1.20) | 2/4 (+0.49) | 3/4 (+1.43) | 4 |
| CIFAR-100 BYOL | MaxHerding | Pair disagreement | 3/4 (+0.90) | 1/4 (-0.79) | 1/4 (-0.79) | 2/4 (+0.02) | 3/4 (+0.66) | 4 |
| CIFAR-100 BYOL | ProbCover | Pair disagreement | 3/4 (+1.17) | 2/4 (+0.32) | 2/4 (+0.32) | 1/4 (-0.38) | 3/4 (+0.56) | 4 |
| CIFAR-100 BYOL | Released U-Herding | Pair disagreement | 3/4 (+0.99) | 0/4 (-1.54) | 0/4 (-1.54) | 3/4 (+0.46) | 1/4 (+0.02) | 4 |
| CIFAR-100 BYOL | Released U-Herding | Prototype regret | 3/4 (+0.53) | 0/4 (-2.00) | 0/4 (-2.00) | 0/4 (+0.00) | 1/4 (-0.44) | 4 |
| CIFAR-100 BYOL | MaxHerding | Leader versus rest | 3/4 (+0.84) | 2/4 (-0.85) | 2/4 (-0.85) | 2/4 (-0.05) | 3/4 (+0.59) | 14 |
| CIFAR-100 BYOL | ProbCover | Leader versus rest | 3/4 (+0.77) | 1/4 (-0.08) | 1/4 (-0.08) | 0/4 (-0.78) | 1/4 (+0.16) | 4 |
| CIFAR-100 BYOL | Released U-Herding | Leader versus rest | 2/4 (+0.50) | 0/4 (-2.03) | 0/4 (-2.03) | 1/4 (-0.03) | 1/4 (-0.47) | 4 |
| CIFAR-100 BYOL | Released U-Herding | Total disagreement | 2/4 (+0.50) | 0/4 (-2.03) | 0/4 (-2.03) | 2/4 (-0.03) | 1/4 (-0.47) | 4 |
| CIFAR-100 SimCLR | MaxHerding | Brier regret | 2/4 (+0.38) | 2/4 (-0.50) | 1/4 (-0.57) | 1/4 (-0.05) | 3/4 (+0.29) | 14 |
| CIFAR-100 SimCLR | ProbCover | Brier regret | 3/4 (+0.86) | 2/4 (+0.24) | 1/4 (+0.17) | 2/4 (+0.69) | 3/4 (+0.63) | 4 |
| CIFAR-100 SimCLR | MaxHerding | Conditional regret | 2/4 (+0.01) | 1/4 (-0.87) | 1/4 (-0.94) | 0/4 (-0.42) | 1/4 (-0.08) | 4 |
| CIFAR-100 SimCLR | ProbCover | Conditional regret | 3/4 (+1.06) | 2/4 (+0.45) | 2/4 (+0.37) | 3/4 (+0.90) | 3/4 (+0.83) | 4 |
| CIFAR-100 SimCLR | Released U-Herding | Conditional regret | 0/4 (-1.10) | 0/4 (-2.11) | 0/4 (-2.18) | 1/4 (+0.25) | 1/4 (-0.23) | 4 |
| CIFAR-100 SimCLR | MaxHerding | Distinct-neighbor Brier regret | 2/4 (-0.03) | 1/4 (-0.91) | 1/4 (-0.98) | 1/4 (-0.46) | 1/4 (-0.12) | 4 |
| CIFAR-100 SimCLR | ProbCover | Distinct-neighbor Brier regret | 3/4 (+0.78) | 1/4 (+0.17) | 1/4 (+0.09) | 3/4 (+0.62) | 2/4 (+0.55) | 4 |
| CIFAR-100 SimCLR | MaxHerding | Pair disagreement | 0/4 (-0.19) | 0/4 (-1.07) | 0/4 (-1.14) | 0/4 (-0.62) | 1/4 (-0.29) | 4 |
| CIFAR-100 SimCLR | ProbCover | Pair disagreement | 3/4 (+1.84) | 3/4 (+1.23) | 3/4 (+1.16) | 3/4 (+1.68) | 3/4 (+1.61) | 4 |
| CIFAR-100 SimCLR | Released U-Herding | Pair disagreement | 1/4 (-0.79) | 0/4 (-1.80) | 0/4 (-1.87) | 2/4 (+0.56) | 2/4 (+0.08) | 4 |
| CIFAR-100 SimCLR | Released U-Herding | Prototype regret | 0/4 (-1.35) | 0/4 (-2.36) | 0/4 (-2.43) | 0/4 (+0.00) | 0/4 (-0.48) | 4 |
| CIFAR-100 SimCLR | MaxHerding | Leader versus rest | 1/4 (-0.41) | 0/4 (-1.29) | 0/4 (-1.36) | 0/4 (-0.84) | 0/4 (-0.50) | 4 |
| CIFAR-100 SimCLR | ProbCover | Leader versus rest | 2/4 (-0.06) | 0/4 (-0.68) | 0/4 (-0.75) | 1/4 (-0.23) | 0/4 (-0.29) | 4 |
| CIFAR-100 SimCLR | Released U-Herding | Leader versus rest | 0/4 (-1.78) | 0/4 (-2.79) | 0/4 (-2.86) | 1/4 (-0.43) | 0/4 (-0.91) | 4 |
| CIFAR-100 SimCLR | Released U-Herding | Total disagreement | 1/4 (-0.40) | 0/4 (-1.41) | 0/4 (-1.48) | 3/4 (+0.96) | 2/4 (+0.47) | 4 |

[Protocol and formulas](VOTE_PROTOCOL.md) · [Original pairs](vote_pairs.csv) · [Screening rule](vote_screen.csv) · [Fresh released measurements](released_seeds.csv) · [Repeated pairs](vote_repeats.csv) · [Averages on common budgets](vote_repeats_mean.csv)
