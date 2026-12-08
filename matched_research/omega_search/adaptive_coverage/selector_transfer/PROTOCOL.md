# Separating Gaussian and radius coverage

Let L contain the images labeled before a batch. B contains selections made so far in the batch. For a representation z with unit-length rows define two marginal gains for adding image i to the current set A:

- Gaussian: g(i,t;A) = max(0, exp(−‖zᵢ−zₜ‖²) − maxₐ∈A exp(−‖zₐ−zₜ‖²)).
- Radius: r(i,t;A) = 1[d(i,t)<0.65] × 1[all a in A have d(a,t)≥0.65].

An empty A gives initial similarity zero. The inner rule f gives each target j a base weight H(j) = Σₜ f(j,t;L). For each possible next image i, maximize Σⱼ ω(j) q(i,j;L∪B). Freeze ω for 100 choices and update outer coverage after each pick. The original combines radius f and Gaussian q. The new pairs use Gaussian twice or radius twice. The Gaussian interpretation uses Gaussian improvement over the nearest labeled image. Summing raw K over the pool would instead measure static density.

| Placement | Weight |
|---|---|
| Plain | H(j) |
| Neighbors | H(j) + Σₜ f(j,t;L) u(t) |
| Center | H(j) + H(j) u(j) |

Compare plain Gaussian/Gaussian to unit MaxHerding and plain radius/radius to unit ProbCover. Compare uncertainty arms within each pair to plain and compare uncertainty estimators at fixed placement. To compare the original and radius/radius across different first batches, report the cold-start difference. Score the shared starting budgets separately from subsequent decisions.

The simpler uncertainty is least confidence using empirical label frequencies among the five nearest labeled images: u(t)=1−max_c n_c(t)/5. Five unanimous neighbors give zero; a 3–2 split gives 0.4. Use the same five-neighbor rule on every representation and noise setting. Least confidence is an established uncertainty sampling score; estimating probabilities from five labeled neighbors and applying the score inside the herding weight are experimental choices. [Raj and Bach, 2022](https://proceedings.mlr.press/v162/raj22a.html)

The planned evaluations use the same 45k eligible images, validation split and clean CIFAR-100 test targets, budgets 100–2,000 by 100, clean and symmetric/asymmetric 20%, 30%, 40%, 50%, and the separately reported official fixed CIFAR-100N fine labels. Validate the clean label order against each feature bank before indexing. Compare MLP and cosine 1NN within a representation. Archived results are eligible for reuse only when the acquisition, representation, annotations and evaluation match.

The literal substitution is a separate sensitivity experiment. Keep the original fixed-radius neighborhood and replace its openness indicator by raw Gaussian similarity: H(j) = Σ_{t∈N(j)} K(t,j). This equals local kernel density. It stays fixed as L grows in the plain arm. Also test each uncertainty placement with each uncertainty estimator, using the same Gaussian outer selection. These arms distinguish literal substitution from the updating MaxHerding marginal.

## Submitted studies

The cluster root is `/cs/labs/daphna/tomn/projects/cifar100_covsplit_20261208`. The selected transfer banks are Barlow Twins and MoCo v2+, each with its own full training and test target vectors. SimCLR was considered; the available bank lacked independent target vectors for the same alignment check. Original matched BYOL controls are archived. Both transfer banks include the full-pool MaxHerding and U-Herding, plain ProbCover, NPC and Weighted NPC acquisition baselines with common all-label evaluation.

| Study | Preparation | Selection or audit | Final export |
|---|---:|---|---:|
| BYOL main | 32845670 | 32845671; fits 32845672 | 32845673 |
| BYOL literal | 32845709 | 32845710; fits 32845711 | 32845712 |
| Barlow Twins main | 32845689 | NPC preparation/acquisitions 32845685/32845686 | 32845706 |
| MoCo v2+ main | 32845697 | NPC preparation/acquisitions 32845687/32845688 | 32845708 |
| Barlow Twins literal | | Separate trajectories and fits | 32845732 |
| MoCo v2+ literal | | Separate trajectories and fits | 32845736 |
