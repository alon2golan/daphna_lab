# Is ImageNet50 missing a useful transformation of uncertainty?

ImageNet50 clean, BYOL only. Adjusted uncertainty improved the full-pool classifier-margin parent by +0.63 pp, yet was within 0.04 pp of released U-Herding. The same adjustment in the released selector was within 0.04 pp of that parent too. Shared coverage reduced the gain. Check one scalar substitution without any additional features, trained models, hyperparameters or changes to sampling.

Take the [background-adjusted margin](../chance_margin_20261212/PROTOCOL.md) u = 2 (p₂ − r)/(p₁ + p₂ − 2r), with r the mean probability outside the top two. The released classifier, original top-two ordering and all-class-tie policy are unchanged. If two independent ambiguity flags have probability u, use either

- **Both** with weight u². Concentrate queries near the strongest ambiguities.
- **Either** with weight 1 − (1−u)². Retain more moderately uncertain targets. If q = (1−u/2, u/2) is the two-class probability after subtracting background, the weight also equals 2(1−∑q²), normalized binary Gini impurity. Gini impurity itself is standard.

These are exact probabilities for hypothetical draws. No random draws are needed by the algorithm. Both inherit the linear weight's invariance to a common additive probability background and a positive common scale. The greedy rule uses weighted sums, so even monotone transformations can change which center maximizes the total. For example, a center covering one target at 0.9 beats two targets at 0.4 each with linear uncertainty. With either, the two obtain 1.28 versus 0.99.

Test each transform separately in the original released U-Herding and the full-pool h=1 classifier-margin implementation. All starts, original raw features, radius or bandwidth handling, seeds, budget and classifier settings stay as in their own parent. Compare with linear adjusted uncertainty and with the unmodified parent at 100, 400, 800 and 1,400 (native MLP) and all 14 budgets (cosine 1NN). Preserve the first-batch tie. Require 3/4 and +0.50 pp over the three main baselines and positive mean over the direct adjusted parent to advance. Require a clear gain against the full panel including released U-Herding for a substantive ImageNet50 claim. A positive result would warrant transfer checks on CIFAR-100 including CIFAR-100N.
