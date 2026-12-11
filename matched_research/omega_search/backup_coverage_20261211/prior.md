## Prior BYOL fit check

The original experiment started both arms with 100 MaxHerding purchases. We recovered the clean-test predictions from all 90 classifiers (15 settings/budgets × six methods), verified every recorded accuracy and test-image ID, and resampled the fixed 10,000 test images within class. Each of 2,048 draws uses the same images across all budgets, conditions and arms, and reselects the strongest comparison method within each budget. Intervals quantify test-image sampling conditional on these fitted models.

| Warm-start result | Gain vs MaxHerding, pp (95% interval) | Gain vs strongest previous arm, pp (95% interval) |
|---|---:|---:|
| Five conditions and three budgets | +0.07 [−0.21, +0.35] | −0.69 [−1.00, −0.51] |
| Clean | −0.87 [−1.26, −0.45] | −1.37 [−1.82, −1.06] |
| Symmetric 30% | +0.55 [+0.09, +0.99] | −0.80 [−1.24, −0.36] |
| Symmetric 50% | +0.07 [−0.42, +0.60] | −1.06 [−1.61, −0.63] |

The strongest previous arm is selected among MaxHerding, lab U-Herding, JS, and the observed and soft ten-hop JS variants. Only 800 labels overlaps the new four-budget screen. The current experiment tests whether choosing the backup objective from the first purchase changes this result. [All previous intervals](prior_warm_intervals.csv) · [Previous methods and results](../../../graph_methods_study/sota/RESULTS.md)
