# Can the scalar discount work in the first batch?

The three-radius rule with the original discount lost on BYOL at 100, 200 and 500, and on ImageNet50 at 100. Vary only the refresh time. In the denominator, sum over every selected center, including those in the current batch whose labels are still unknown. This makes the weight usable from the second selection. No annotation is needed for this update.

For each candidate i and target j take the old greedy gain with the same weight 1/(1+m_j) and the same directed kernel. Adding i immediately increments m_j by (z_iᵀz_j)² and refreshes b_j=max(b_j,K_ij). Since every weight and every uncovered gain are nonnegative and nonincreasing, their product also never increases. Each stale score is a valid upper bound. The exact lazy greedy search uses the same integer rounding as the batch rule. No new query or extra graph is involved.

Two matched checks set before scoring. Use the previous three-ball average on every bank and separately check the historical single ball on every bank. Compare each to its own 100-at-once discount and unweighted parent, as well as all the controls in DISCOUNT_SWEEP.md. Same 1NN classifier, budgets, synthetic draws and official human annotations. This is a pilot motivated by observed first-batch results.

SHA-256 of the locked pre-score manifest is 577ad71f06e975993074f5243ca5238f23c8b515695d56bedfd7ed230d5ac687.
