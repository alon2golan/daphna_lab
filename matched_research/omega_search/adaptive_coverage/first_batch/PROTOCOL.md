# Does the first 100 explain the remaining clean-data gap?

All previous H trajectories began with the same 100 images as MaxHerding. This allowed an exact warm-start comparison. Plain ProbCover bought a different first batch and had 45.63% clean 1NN accuracy there, versus MaxHerding's 40.69%. Also, adding 1+u to H reduced clean 1NN in both 40k pool replications. These observations motivate isolating the first 100 purchases with a geometry-only change.

Use the same rule from an empty purchased set. A target j receives H_j = Σ_{t∈B(j)} 1[t has no purchased radius neighbor]. At zero purchases every target is open. H_j is simply the number of images in j's original radius ball, including itself. Use that vector for the original Gaussian greedy first batch. Keep it fixed for the 100 picks, just as weights are held fixed in every other batch. This supplies a naturally defined cold start without a new parameter.

| Weight at zero labels | Weight from 100 labels onward | Comparison |
|---|---|---|
| 1 | 1 | Original MaxHerding |
| 1 | H | Previously studied H |
| Radius-ball size | 1 | Change just the first batch |
| Radius-ball size | H | Apply H from the very first purchase |

Within each row only target weights change. All four start empty and use the same Gaussian selector, features and all-purchased classifier. For the original vs new H comparison the first 100 change by design. Later purchases respond to that changed history. Comparing the two new rows holds their first batch identical and isolates the later weight. Replay the native unit-weight first batch exactly, verify the new first batch using its label-free native weights and rebuild the sparse positive-gain cache for that order. All draws share the same geometric trajectory within each row.

Score all 20 cosine 1NN checkpoints and the five primary native MLP budgets of 400, 800, 1200, 1600, and 2000 in every condition. Include official CIFAR-100N separately, plus clean and symmetric/asymmetric 20/30/40/50% on the same verified BYOL split. Primary advancement requires at least 0.5 pp and four of five wins versus **each** of Max, lab U and original 1+u on clean plus six of eight synthetic conditions or all four rates within one family. To attribute gains to the changed first batch also require a positive mean contrast against the corresponding row with unit first weights in that same group. Report direct ProbCover, both matched contrasts and every miss. The experiment tests the original 45k discovery split. Further confirmation requires a new acquisition pool or noise draws.
