# How strongly should a second representative be discounted?

Exploratory follow-up to the pool-radius study. Choose the **same** three-radius average on all five banks. This was the best of eight rules on average across the five clean banks against the matched controls. The choice is post hoc. Freeze all runs below before computing their additional scores. Never choose a formula separately for an encoder, budget or noise rate.

Keep the first 100, directed shared kernel, within-batch coverage, batch size, annotations and 1NN fixed. Change only the between-batch weight. Let a = z_jᵀz_s and m = sum_s a². Compare to the existing uniform and 1/(1+m) controls.

* Half power uses (1+m)^(-1/2). A second representative can still help with a noisy first label.
* Double power uses (1+m)^(-2). This is the derivative of m/(1+m), a saturating coverage utility. It tests the opposite tradeoff.
* Close matches uses 1/(1+sum_s max(0,a)^4). This counts nearly aligned representatives and downweights broad incidental overlap. If a=.5 one example counts as 1/16 instead of 1/4.

Primary measure is clean 1NN in 100-label increments up to 1400, per bank against the strongest of MaxHerding, classifier-weighted full-pool U-Herding, the previously evaluated fixed ProbCover radii and the matched mixture without shared votes. Inspect the larger available controls and the isolated gains over the same directed kernel. Report symmetric, asymmetric and official CIFAR-100N separately. Include 1500–2000 as a secondary check. Synthetic results have one paired draw each. No test example or observed class enters the ordering.

SHA-256 of the order manifest before evaluation is 0a98922d0d0e26b0a70aa01a0a2061f3948c4a9b810eb03460afd995f2bb1d88 (45 histories including repeated controls).
