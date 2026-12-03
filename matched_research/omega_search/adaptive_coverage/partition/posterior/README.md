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
