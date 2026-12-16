# How many classes can one graph direction stand for?

In retrospective diagnostics the 90th percentile of total graph overlap in class units was 15.23 on BYOL and 13.47 on Barlow Twins. It was only 3.13 on ImageNet50. The leading-class discount showed its biggest losses on the first two. Test a correction fixed across encoders. Compare both to leading and scalar. This is an exploratory refinement.

Fix e_j = max(1, C/N sum over all eligible t of (z_jᵀ z_t)²). Each eligible image contributes at most one before the C/N scaling. If classes are exactly balanced, one class contributes at most one class unit. Hence for large e a single class can explain at most a fraction 1/e of the total mass. The actual subsets can be imbalanced, so e is a proxy, not an observed class count.

Keep the three-ball kernel, first 100, graph, previous labels and between-batch updates identical. Let m be total support and h be support for the leading observed class. Two versions of the discount:

* **Volume blend** uses count m−(m−h)/e. This is a weighted average of h with weight 1/e and m with weight 1−1/e. Primary test.
* **Volume cap** uses min(m, e h). This limits the total to e copies of the strongest class evidence. An optimistic estimate of the evidence in the e most common classes.

In both cases use 1/(1+count). When e=1 these reduce to leading, and for large e both approach scalar. Compute e once from training features only using the smaller ZᵀZ matrix. Validate all five clean banks and all four human conditions. The two rules must be tested on all banks and reported even when they lose. Prioritize any rule showing a clean 1NN gain over leading on both BYOL and Barlow without a substantial regression elsewhere. An extra fitted classifier requires encouraging cross-bank validation. Keep the primary class-vote test independent of the outcome here.

Locked 36 orders before scoring (SHA-256 c50b9e78252f15c108fc785e5e2f7ad38459d8120615cecf9744dd563f317c08). Validation pilot versus leading on BYOL and Barlow gives +0.119 and −0.130 points for blend and +0.035 and −0.114 for cap. Neither satisfies the pilot criterion. Keep both in the 1NN comparison only.
