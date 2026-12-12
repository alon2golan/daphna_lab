# Inverse local dimension for coverage

Frozen before computing the orders. Make just one change to each parent. In the sum of new coverage over targets, replace each unit weight with the same fixed function of eligible training features. No changes to the radius, bandwidth, classifier, candidate pool, seed or number of labels.

For target j let r₁,…,r₁₃ be the sorted positive distances to its 13 nearest other training examples. Use the previous studies' neighborhood size and set

    ωⱼ = (1/12) Σ_{i=1}^{12} log(r₁₃/rᵢ).

This is the inverse local dimension statistic of [Levina and Bickel](https://papers.nips.cc/paper/2004/file/74934548253bcab8490ebd74afed7031-Paper.pdf). The hypothesis concerns using this statistic as the target vote in [ProbCover](https://openreview.net/forum?id=u6MpfQPx9ck) and [MaxHerding](https://arxiv.org/abs/2407.12212). If a local ball's mass grows as r^d, the probability of falling within fraction q of its radius is q^d. The mean of −log(q) is then 1/d. The statistic gives extra influence to targets near a tight group within a broader neighborhood and is invariant to uniform rescaling of each neighborhood's distances. It can also favor duplicates. Exclude zero distances from the estimator only. A point with all 13 equal radii gets zero weight.

[Thummala and Abdelrazek](https://iclr.cc/media/iclr-2026/Slides/10012774.pdf) also study how low-dimensional examples affect early acquisition. The experimental contribution here is to weight the newly covered targets by inverse dimension. The selected center itself can have any dimension.

At every step select the eligible unselected center i with largest sum over j of ωⱼ max(Kᵢⱼ−cⱼ, 0), updating cⱼ to max(cⱼ,Kᵢⱼ) immediately. K is the unchanged binary radius-0.65 ball or the raw h=1 Gaussian. Require exact unit-weight replay of both archived parent orders for all 1,400 labels. Geometry alone determines the orders, reused across annotation conditions. The stock 300-epoch MLP uses all accumulated labels.

Primary endpoint is clean test accuracy with the original MLP, seed 0, separately on CIFAR-100 SimCLR, CIFAR-100 BYOL and ImageNet50 BYOL. Also measure symmetric and asymmetric 20/30/40/50% and the separately aligned official CIFAR-100N vector after full clean vector verification. The same original annotation vector is shared across arms. Use clean test labels throughout. Secondary evaluator is unchanged cosine 1NN every 100 labels to 1,400.

Screen MLP budgets 100, 400, 800 and 1,400. A condition advances with at least three strict wins and ≥+0.50 pp mean vs the strongest of MaxHerding, classifier U-Herding and fixed ProbCover at each budget. An advancing arm gets the remaining budgets for that condition, including paired human labels for CIFAR. Report own parent separately. The target is repeated success at 12/14 or better with ≥+0.50 pp across both datasets under the same condition. Secondary checks include the eight available controls and a separate evaluation by noise rate. The four budgets are part of the curve, so completing a curve is descriptive and cannot replace an independent confirmation.
