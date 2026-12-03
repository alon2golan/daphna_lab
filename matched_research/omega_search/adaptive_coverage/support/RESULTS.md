# The original neural head favors counting unrepresented neighbors

Both complete methods changed only the target weight of the Gaussian MaxHerding marginal. Hard support gives target j one vote for each still-uncovered image in its radius. Vote support gives those images full weight and discounts already-covered images according to the agreement of their purchased labels. Each row below is the mean difference in neural test accuracy, in percentage points, over the 17 budgets from 400 to 2,000. Joint wins count budgets where the candidate beats all three controls at once. U is the lab's fixed-bandwidth U-Herding. These are discovery outcomes on one 45k split with one annotation vector per condition.

| Hard support | vs Max | vs U | vs 1+u | Joint wins |
|---|---:|---:|---:|---:|
| Clean | +1.04 | +0.25 | +0.69 | 9/17 |
| Symmetric 20% | +0.32 | −0.31 | +0.00 | 4/17 |
| Symmetric 30% | +0.77 | −0.23 | +0.20 | 3/17 |
| Symmetric 40% | +2.95 | +1.55 | +2.35 | 15/17 |
| Symmetric 50% | +1.69 | +1.73 | +1.69 | 14/17 |
| Asymmetric 20% | +1.45 | +1.82 | +0.78 | 16/17 |
| Asymmetric 30% | +1.33 | +1.46 | +1.07 | 16/17 |
| Asymmetric 40% | +1.48 | +0.81 | +1.05 | 13/17 |
| Asymmetric 50% | +1.10 | +1.47 | +0.95 | 12/17 |
| CIFAR-100N human | +0.48 | −0.25 | +0.03 | 7/17 |
| All ten, equal weighting | +1.26 | +0.83 | +0.88 | 109/170 |

Hard support beat Max individually at 148/170, U at 120/170 and original 1+u at 132/170. Plain ProbCover exceeded it by 0.35 pp overall. Five conditions met the 14/17 and 0.5 pp thresholds against each comparator. Four also had at least 14 simultaneous wins. The asymmetric-40 result illustrates the distinction. Its budgets missed different individual references, leaving 13 simultaneous wins.

Vote-discounted support averaged +0.25 vs Max, −0.19 vs U and −0.13 vs 1+u on the neural endpoint, with 52/170 joint wins. On cosine 1NN it gained +1.40, +1.41 and +0.94 respectively, with 151/170 joint wins. Both methods trailed plain ProbCover at every 1NN checkpoint in the 400–2,000 range. Model choice changes the ranking.

The paired test-image intervals average each image's correctness difference across budgets before estimating uncertainty within its clean test class. For hard support versus U, the 95% intervals are +0.31 to +1.30 at asymmetric 40%, +1.11 to +1.99 at symmetric 40%, −0.16 to +0.66 on clean and −0.67 to +0.16 on human labels. They condition on these acquisitions and training runs. The separate confirmation changes annotations and head seeds. [Exact weights](PROTOCOL.md) · [All measurements](accuracy.csv) · [Paired intervals](paired_intervals.csv) · [Independent protocol](../support_confirmation/PROTOCOL.md)
