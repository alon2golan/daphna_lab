# Cross-view disagreement failed the matched test

Across the five neural budgets and ten annotation conditions, the candidate gained 1.266 points over plain MaxHerding. Adding disagreement to the existing H weight cost 0.092 points on average. The control using the same two views’ internal ambiguity also beat the proposed disagreement score. All 20 histories passed the original dense second-batch parity check. All 100 original native MLP fits and 400 independent 1NN checkpoints finished. CPU and native 1NN matched exactly at all 100 overlapping checkpoints.

| Reference | Native MLP gain across 50 pairs | Strict wins | 1NN gain across 170 pairs | Strict wins |
|---|---:|---:|---:|---:|
| MaxHerding | +1.266 | 44 | +0.942 | 156 |
| Lab fixed-bandwidth U | +0.787 | 35 | +0.942 | 142 |
| Original 1+u | +0.865 | 32 | +0.479 | 116 |
| Raw uncovered support H | −0.092 | 18 | −0.164 | 65 |
| H with original center 1+u | −0.177 | 19 | −0.480 | 46 |
| Within-view ambiguity control | −0.158 | 21 | −0.282 | 58 |

On the native MLP the candidate beat the released adaptive-bandwidth U selector by 1.246 points (35/50 wins, one tie) and trailed plain ProbCover by 0.566 (18/50 wins). Both are external acquisition comparisons using their own cold start. The three-baseline success threshold was met only at asymmetric 30%, 40% and 50%. At asymmetric 20%, the candidate beat original 1+u by 0.568 on average, with three wins in five budgets. At asymmetric 50%, its means were +0.846 vs H, +1.018 vs the old outer 1+u, +0.798 vs ambiguity and +0.518 vs ProbCover. The registered broad and family criteria both failed. CIFAR-100N gave +0.120 vs H and −0.304 vs old outer. These are single seed-zero BYOL acquisition/evaluation results.

**Numerical example.** With two purchases labeled cat and dog, BYOL ranks cat first while Barlow ranks dog first. Two draws with replacement include the first rank with probability 3/4. Then `p=(0.75,0.25)` and `q=(0.25,0.75)`, giving `d=0.25` and `a=0.375`. For `H=4`, the candidate weight is 5 and the ambiguity-control weight is 5.5. If the rankings match, the candidate returns to 4. Both multipliers have the same nominal range. On the shared first-100 purchase set their actual mean bonuses were 0.124 for disagreement and 0.509 for ambiguity, averaged over the 45,000 targets and ten conditions.

`accuracy.csv` contains 100 native fits. `one_nn.csv` contains 400 independent scores. `paired_mlp.csv` gives each reference difference in all 50 budget–setting pairs; `scorecard.csv` gives per-setting means and wins. Run `python report.py` to reproduce the two native tables and promotion checks. Slurm jobs 32757490, 32757492, 32757493 and 32757494 prepared the aligned inputs, generated 20 histories, replayed 1NN and fit the native classifiers. Jobs 32757495 and 32757496 exported the two audited tables.
