# Noise audit for frozen selectors

Freeze both immediate rules and their own matched unit-weight and coverage parents before any simulated draws. Compare to the historical and finer plain PC, the original PC and MaxHerding. Include all existing clean and human annotations. Exclude classifiers and acquisition procedures that depend on the observed labels from this calculation. Keep their actual noisy comparisons separate. The previous single-draw results are known.

For one test image let s be the closest selected image. Its identity is fixed before observing any label. Let Y_s be its clean class and T be the class transition matrix. Its expected correctness is T[Y_s,Y_test]. For the symmetric law with C classes a fixed fraction ρ of the full training labels is changed uniformly to another class, so with clean accuracy a expressed as a fraction

    E[accuracy] = (1−ρ)a + ρ(1−a)/(C−1).
    E[paired gain] = (1−ρ C/(C−1)) × clean gain.

This identity follows by conditioning on whether the nearest image has the correct clean class. It needs no independence between test predictions. A single noisy representative often affects many test images. For asymmetric noise use the actual within-superclass successor for CIFAR and the class successor for ImageNet50. The correctness if all owners were replaced by their successor substitutes for (1−a)/(C−1).

Check with 200 fresh paired draws on the full training array at each condition. For each draw use a shared uniform permutation and replacement offsets for symmetric flips. For asymmetric CIFAR use a shared uniform per image and the fixed successor, for ImageNet50 reuse the permutation and the fixed successor. These are the same marginal noise processes as the study, using new random streams, coupled across rates for a given draw. Every strategy and encoder on a dataset gets exactly the same full annotation vectors, and the 20 nested budgets reuse them. No posterior relabeling. Preserve official CIFAR-100N separately. Report exact mean vs the strongest fixed-selector mean, also the probability of beating all the fixed controls on an individual draw. Maximizing per draw and maximizing means are different comparisons.
