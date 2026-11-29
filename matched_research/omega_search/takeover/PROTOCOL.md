# Expected nearest-label takeovers

Changing a 1NN prediction requires beating its current nearest labeled image. The size of the similarity increase carries no class label. Native herding gives larger gains for larger similarity improvements. Keep its exact objective and change one target weight so that a typical successful takeover counts as one unit for each target.

At the beginning of each batch, set c_j to the maximum similarity between target j and the acquired set. For every candidate i let g_ji = max(0, S_ji − c_j). Define d_j as the mean of g_ji over just the candidates with g_ji > 0. Set omega_j = u_j / d_j, with omega_j = 0 if no candidate can improve on the current anchor. Here u_j is the existing bootstrap backup instability. The removed anchor is used only to compute uncertainty. The coverage calculation still uses every purchased image. All methods start from the same unit-weight first batch.

For a uniformly drawn candidate that would take over target j, E[g_ji/d_j | takeover] = 1. This makes the score comparable between targets whose typical successful improvements occur at different similarity scales. The selector still maximizes the original weighted sum. This normalization uses no class annotations from candidate images.

Compare against risk-only herding (d_j omitted), the normalization-only control (u_j set to one), and MaxHerding. Test the three fixed 5,000-image pools at 400, 800, 1,200, 1,600 and 2,000 labels. Symmetric noise is the prespecified primary domain from the earlier instability pilot. A candidate needs +1 pp mean over MaxHerding, positive means against both ablations on the two replication subsets and a majority of winning budget cells. Human, asymmetric and clean conditions remain separately visible.
