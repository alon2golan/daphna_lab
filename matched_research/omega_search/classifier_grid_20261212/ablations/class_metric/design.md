# Protocol for class covariance and unit normalization

Use both original prototype readouts, Local (13 neighbours) and Global. Keep exponent 0.25, original centering and original neighbour indices. All 36 budgets, three feature banks, all three acquisition procedures, four symmetric noise rates, separate official human labels on both CIFAR banks. Draw 0 with the original ten random orders. Check the two original readouts against saved counts. No query or validation sample participates in fitting.

1. Change the final similarity only. Compute within-class covariance in the original transformed unit support features, dividing by the observed class count. Use the arithmetic mean for centering. Include the literal covariance, ridge-regularized covariance, diagonal matrices, inverse matrices and diagonal Mahalanobis distance. Apply identity plus scaled covariance before inversion because dimensions greatly exceed class counts. Keep a pure zero covariance for singletons in the literal test, and regularize it toward identity in the other tests.
2. Test normalization separately. Change input, transformed support and class prototype normalization independently. Drop prototype normalization using either the literal sum or the mean. Check the invariance to positive query scaling explicitly. For the raw-input comparison use the same 13-neighbour graph as the earlier ablation. Focus the scorecard on mathematically distinct rankings.
3. Choose within each family using validation means, then report paired clean test differences against the corresponding original head. Keep low, middle and high label cutoffs at 2,000 and 6,000. Use the same reference per head, equal weight per bank, selector, noise rate and checkpoint within each range. Treat all experiments as exploratory.

## Reproduction and findings

Run `python experiment.py first` to verify inputs, make transformed features and run the normalization grid. Run `python experiment.py metric` to evaluate the class matrices. The experiment uses MPS when available, or CPU. Run `python test_metrics.py` to check all 15 class rules against explicit dense matrices on a tiny example with absent classes and a singleton. Run `python collect.py` to check and combine complete scores and produce paired.csv, replay.csv and the dashboard files. The last step needs only the committed counts and the preceding extended study. It never replaces the original results.

Each family was tested on both original heads. Of 54 configurations, five replay previously measured settings. On the 36,720 paired test counts of these five, 38 differed by one correct prediction, consistent with rounding on near ties. The dashboard uses the archived values for all five. Every new variant is entered once in the 509-setting grid.

| Change to Local | Clean gain (pp) | Symmetric 20–50% | CIFAR-100N |
|---|---:|---:|---:|
| Exact class covariance in dot product | −18.83 | −9.08 | −11.54 |
| Inverse of identity plus 0.01 times dimension times class covariance | +0.31 | −0.96 | −0.86 |
| Omit transformed support normalization | −0.01 | −0.003 | +0.05 |
| Use ordinary class mean | −2.29 | −3.28 | −3.33 |

Across all 36 checkpoints, the weak regularized inverse won 239/324 clean comparisons on Local and 244/324 on Global. It underperformed on noisy labels. Report the inverse as a clean-data candidate only. The exact class covariance maps singleton classes to zero. The diagonal distance includes the class-specific quadratic terms, whereas the full inverse experiments change the inner product only.
