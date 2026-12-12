# What is published

Calder et al. place centered class labels at labeled graph vertices and explicitly allow reweighting a class’s source through a shared class multiplier. Here the multiplier is an individual anchor’s Voronoi cell size, so two anchors with the same observed class can have different strengths. We keep their final classifier class multipliers frozen. [Poisson learning, ICML 2020](https://proceedings.mlr.press/v119/calder20a.html).

Miller and Calder use Poisson reweighting to define a graph-Laplacian acquisition function. Here the selected labels are fixed and only the classifier’s source changes. [Poisson-reweighted Laplacian uncertainty sampling](https://epubs.siam.org/doi/full/10.1137/22M1531981).

Loog’s NNeW already uses the number of target samples assigned to each source’s nearest-neighbor Voronoi cell as its importance weight. Its geometry is exactly the source of our mass; the prospective test is plugging that established weight into the centered Poisson forcing with active labels. The surrounding nearest-neighbor covariate-shift literature also studies matching and estimation. [Loog, Nearest Neighbor-based Importance Weighting](https://arxiv.org/abs/2102.02291) · [Nearest neighbor sampling for covariate shift adaptation](https://www.jmlr.org/papers/v25/24-0890.html).

## A check on the noise argument

On a fixed label-independent selected set with $C$ classes, a symmetric flip at rate $\eta$ sends an observed one-hot expectation to $(1-\eta-\eta/(C-1))e_i+\eta\mathbf1/(C-1)$. Subtracting the weighted mean cancels the additive constant. The expected raw source at anchor $i$ is therefore the same positive scalar times its clean source at the studied rates. This observation applies to unit and mass arms alike. The test argmax, random observed class-balance factors and label-dependent released stopping time prevent an immediate accuracy guarantee. Unequal weights also reduce the effective number of independent noisy anchors to $(\sum_i w_i)^2/\sum_i w_i^2$, reported per budget in `mass_audit.csv`.
