# Kernel residual variance as the coverage weight

The clean condition is primary. Compare three 5,000-image pool draws (20261129, 20261130, 20261201) at 400, 800, 1200, 1600 and 2000 labels. Secondary domains are symmetric and asymmetric 20/30/50% and fixed human CIFAR-100N. At each budget the methods observe stored annotations only, and test their 1NN predictions against the original clean CIFAR-100 test labels. Since all three acquisitions are label-free, each ordered acquisition can be scored with every annotation vector.

Use exactly the prior native RBF coverage, common first 100, and 100-query batches. At the start of each batch compute

    constant:       omega_j = 1
    nearest:        omega_j = 1 − max_{i in L} K_ji²
    all acquired:   omega_j = 1 − K_jL K_LL⁻¹ K_Lj.

The final weight is the squared distance from the kernel feature of target j to the span of all acquired kernel features. With a noiseless Gaussian process it is the posterior variance. Replacing the span by a line through the closest acquired feature gives the second control. The kernel and greedy weighted coverage objective are identical in all arms. Positive semidefiniteness makes these weights nonnegative. Compute with a block Cholesky factor in float64. Only roundoff below zero is clipped. The run fails on a singular block rather than silently regularizing.

Kernel interpolation already uses this variance (the squared power function) for point selection. The specific proposal is to use it as the target weight in the existing batch-herding objective. [De Marchi, Schaback and Wendland, 2005](https://www.research.unipd.it/handle/11577/121431)

Before scoring, set the replication gate at +1 pp mean over MaxHerding in clean or a prespecified secondary domain, wins in strictly more than half of the paired comparisons, and positive gain and majority wins against the nearest-anchor control in the same domain. Replicate promising outcomes on two previously unused candidate pools. Nested test checkpoints and shared evaluation images yield descriptive win counts.
