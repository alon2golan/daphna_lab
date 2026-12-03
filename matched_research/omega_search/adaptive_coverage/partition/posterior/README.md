# Posterior uncertainty of each cluster's class proportions

Keep the same MaxHerding score and frozen 100-way spherical feature partition; change only the target weights. Within each feature cluster, a categorical model for observed annotations has a symmetric Dirichlet prior with total concentration one. This assumes exchangeability within a cluster and estimates the distribution of the observable annotations. It uses no noise-rate parameter. For cluster g with n purchases and n_c acquired annotations in class c, the posterior mean class probability is p_c=(n_c+1/100)/(n+1).

| Weight | Formula for each target's cluster |
|---|---|
| Posterior variance | (1−Σ p_c²)/(n+2) |
| Count-only variance control | 1/(n+2) |
| Expected one-label variance reduction | (1−Σ p_c²)/(n+2)² |
| Count-only reduction control | 1/(n+2)² |

The variance is exactly the trace of the covariance of the cluster's latent class-probability vector. A future observed class k changes the posterior mean by (e_k−p)/(n+2); the expected squared norm of that change is (1−Σ p_c²)/(n+2)². By total variance this is the expected decrease in trace posterior covariance. Applying these probabilities to cover targets remains a heuristic because one candidate can cover targets from several different clusters.

Freeze two previously unused pool seeds, 20270106 and 20270109, and the original noise generator before scoring. Each selects a 5,000-image eligible pool, eight fresh independent noise vectors for symmetric/asymmetric 20/30/40/50%, and the common clean and human CIFAR-100N vectors. Validate the fixed human label order on the full original bank before any subset. Compare both models against unit MaxHerding, original 1+u, and the matching count-only control with the same frozen features, first purchases, query batches, budgets and held-out clean test labels. The outcome is all-label cosine 1NN. Primary budget window 400–2,000 by 100. Consider a larger neural test if the model beats Max and original 1+u by 0.5 pp with majority wins on both new pools in the same broad domain, and improves its count-only control in that domain on both. Final neural promotion uses the study-wide criteria.

Two-pool 1NN screening selected posterior variance. Its CIFAR-100N gains over MaxHerding / old 1+u / count-only were +0.76 / +0.76 / +0.06 and +0.84 / +0.55 / +0.33 percentage points. Across asymmetric 20–50% rates they were +0.72 / +0.98 / +0.27 and +0.61 / +0.66 / +0.09. Clean gave +0.51 / +0.90 / −0.42 and +0.33 / +1.05 / −0.10. The expected one-label reduction missed the common-domain screening threshold. Exact condition- and seed-level comparisons, including missed settings, appear in summary.csv; both accuracy_<seed>.csv files contain every purchase budget.

The larger follow-up freezes the variance rule and matching count-only ablation across all ten original 45,000-pool conditions. Its primary metric, plan, three controls, and promotion thresholds follow the shared native protocol. Distinct observed labels can produce distinct histories for the posterior arm. The count-only ablation uses one shared history across all conditions. Each arm's full 400→500 batch is checked against original dense native greedy selection. No pilot scores are included in native follow-up statistics.

Cluster structure and empirical label impurity have prior art, including hierarchical uncertainty estimation and adaptive Gini-based region splitting. The proposed variation places the trace of a Dirichlet posterior covariance into the target-weight slot of fixed-kernel MaxHerding. The displayed variance describes the fitted categorical model. Greedy purchases within a feature cluster need not constitute a uniformly random sample. [Dasgupta & Hsu, ICML 2008](https://icml.cc/Conferences/2008/papers/324.pdf) · [Region-Based Active Learning with Hierarchical and Adaptive Region Construction](https://pmc.ncbi.nlm.nih.gov/articles/PMC6953978/)
