# Local and Global ablations A–D · 100–2,000 labels

[Dashboard](http://127.0.0.1:18510/neighbour-ablations?study=abcd) · [Design](README.md) · [Validation choices](locked.json) · [Previous 509-setting comparison](../low_budget_summary.csv)

## Which choices held up?

The clean reference is Blend 13 with β=30. The symmetric reference is Local 100 with λ=0.5, α=0.75. Both ranked first by validation accuracy in the previous 100–2,000 study. This differs from selection over the full 10,000-label horizon.

| Validation choice for each family | Clean accuracy | Gain (pp) | Wins | Symmetric accuracy | Gain (pp) | Wins |
|---|---:|---:|---:|---:|---:|---:|
| Prior | 63.566% | — | — | 57.752% | — | — |
| A · Blend ratio | 63.566% | 0.000 | same | 57.759% | +0.007 | 349/720 |
| B · Local | 63.449% | −0.117 | 75/180 | **57.809%** | **+0.057** | 533/720 |
| C · Global exponent | 63.569% | +0.003 | 89/180 | 57.762% | +0.010 | 358/720 |
| D · Class covariance | **63.680%** | **+0.114** | 115/180 | — | — | — |
| C · One shared setting | 63.530% | −0.036 | 62/180 | 57.691% | −0.062 | 348/720 |

Each family uses its own validation choice for each column. The bottom row fixes the overall joint validation choice across both columns. Validation selected the same family winners as the test family means for the clean and symmetric comparisons. The highest scoring individual settings in hindsight differed from the locked choices. The clean test maximum was D, Blend 13 with β=60 and ρ=0.005 on both sides (63.728%). The symmetric test maximum was B, Local 75 with λ=0.625 and α=1.125 (57.832%). Do not use those test maxima to estimate expected performance.

### Clean

D uses Blend 50 with β=30 and ρ=0.01 on both sides. It won 16 of the 20 mean budgets. The difference was +0.284 pp on CIFAR-100 BYOL, −0.124 on CIFAR-100 SimCLR and +0.181 on ImageNet50 BYOL. Holding Blend 50 fixed and changing only the class adjustment gave +0.137 pp, including essentially zero through 1,000 labels and +0.273 pp thereafter. All 63 D settings improved their own unadjusted controls on average (+0.118 pp across pairs).

### Symmetric 20–50%

B uses Local 75 with λ=0.75 and α=1.25. It won 15 of 20 mean budgets. Gains over Local 100 averaged +0.090, +0.069, +0.048 and +0.021 pp at 20, 30, 40 and 50%. Gains were +0.043, +0.087 and +0.041 pp across the three feature banks respectively. The three individual runs gave +0.062, +0.052 and +0.057 pp. The first 1,000 labels averaged −0.005 pp and 1,100–2,000 averaged +0.119 pp. The gain was +0.074 versus the same λ and α with 13 neighbors, +0.156 versus Blend 13 with β=60 and +0.338 versus Blend 13 with β=30. B improved all 12 comparisons of 75 versus 25 neighbors under noise and none under clean labels. D has no synthetic results.

### CIFAR-100N

The human-label control uses the original fixed vector and the earlier Blend 13 with β=30 as reference. The clean D choice lost 0.998 pp, the symmetric B choice lost 0.032 pp and the joint C choice gained 0.023 pp. All 63 D settings lost to their own matched controls, averaging −0.395 pp. This argues against enabling the class adjustment universally.

## How to read the evidence

For each bank, selection, noise level and budget, average the ten Random orders within each run, then average the three runs before counting a strict win. Random, MaxHerding and ProbCover have equal weight. There are 180 clean, 720 symmetric and 120 human comparisons. The same test images and nested budgets recur. Only Random varies across clean and human runs. The symmetric draws also vary. These counts are descriptive. The gains do not establish SOTA. The strongest comparison here is to the earlier validated low-budget classifiers.

## Rebuild

Run `python build_report.py` here using the archived validation and test counts plus the earlier dashboard archive. The builder checks the validation lock, protocol, all order hashes, prior counts and score ranges. From the repository root run `python vast_herding_dashboard_20261120/test_neighbour_interpolation.py`. The dashboard module's `export()` returns the per-setting results including individual runs.

The separate Random 25k supervised fits missing after the first retry were resubmitted on Phoenix as array 33016933 with tasks 86–89 and 98–100. Node exclusions cover arion-01, arion-02 and creek-03. Only absent cells with failed original tasks were submitted. The Random page continues to refresh verified fit records while connected.
