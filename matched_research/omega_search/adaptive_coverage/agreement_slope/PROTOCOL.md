# Learning which improvements in coverage predict label agreement

MaxHerding values the same increase in similarity equally at every target. Suppose that when the best purchased neighbor has similarity `s`, its chance of supplying a matching label is `p(s)`. Improving similarity by a small amount `d` improves predicted agreement by approximately `p'(s)d`. Insert this slope as the sole target weight in MaxHerding. The original Gaussian kernel, selection objective, initial batch, feedback, and classifiers stay paired. This is a first-order approximation to nearest-neighbor agreement. The original neural classifier is the primary empirical endpoint.

1. At the start of a batch, hide one bought image's label from its own neighbor search. Find the *other* bought image most similar to it. Record their similarity and whether their observed labels agree. Do this for every purchase. A similarity tie goes to the earliest purchase.
2. Rescale the recorded similarities linearly between their minimum and maximum. Call the result `x`. A pool similarity outside this observed range gets the nearest endpoint's slope. With a constant range use the midpoint for everyone.
3. Fit three numbers to the purchased matches by least squares. Write the agreement trend as

       p(x) = a + left (x − x²/2) + right x²/2.

   The two endpoint slopes `left` and `right` must be nonnegative. The intercept is free. The curve chooses whether extra similarity matters more to poorly or well represented targets. A straight line has the same slope everywhere and recovers ordinary MaxHerding.
4. For each pool target j, find its current best similarity to any purchase and rescale it to `x_j`. Give it weight

       ω_j = (1 − x_j) left + x_j right.

   A zero slope everywhere falls back to unit weights. A common positive multiplier has no effect on the greedy choice. Freeze these weights for 100 acquisitions. Each time pick the image that maximizes the original sum of positive Gaussian improvements. Observe the new labels and repeat. The first 100 picks are shared with MaxHerding. All purchased labels train the original 300-epoch MLP.

For example, if the fitted endpoint slopes are 0.2 and 0.8, the weights are 0.35 at x=0.25 and 0.65 at x=0.75. The second target gets greater value per unit of similarity improvement. A fixed rising-slope ablation uses the same coordinates with `left=0`, `right=1`, without label values. The two published herding references and original 1+u remain separately visible.

**Symmetric-noise calculation.** For a *fixed pair* with independent symmetric flips to another of C classes at rate e, let λ=1−Ce/(C−1). The probability of observed label agreement equals `λ² times true agreement + (1−λ²)/C`. This follows by taking the inner product of the two corresponding rows of the noise transition matrix. Fitting an unrestricted intercept absorbs a constant shift. Multiplying every response by a positive constant multiplies both fitted slopes by that constant, so their normalized population weights are invariant under this model on a fixed pair distribution. Finite purchased cohorts, adaptive selection, asymmetric corruption and human labels need empirical checks. Pairwise noisy-label modeling has prior art. This experiment tests its use in a coverage *derivative*. [Class2Simi](https://proceedings.mlr.press/v139/wu21f.html), [MaxHerding](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/11051.pdf).

**Prospective screen.** Run the complete acquisition trajectories for both arms on the original 45k split. Use a native MLP screen at 400, 800, 1200, 1600 and 2000 on clean, fixed human CIFAR-100N and both noise types at 20–50%. Verify all 20 cosine 1NN budgets separately. Promote the learned rule to the remaining MLP checkpoints if it gains at least 0.5 pp and beats each of the three herding references at four of five budgets on clean and at least six of eight synthetic settings, or if it achieves this at all four rates of a single noise family. Report fixed-human performance and the label-free ablation even on failure. The full 14/17 and fresh-draw criteria still apply. The next batch's acquired labels also provide a prospective check of agreement prediction, scored against a constant purchased-agreement predictor. These diagnostics never enter acquisition.
