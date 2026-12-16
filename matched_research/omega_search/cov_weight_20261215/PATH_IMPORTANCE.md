# Transfer the reach of a path to a single weight

The prior [path controls](FERMAT.md) and the new [peer comparison](PEER_DIVERSITY.md) suggest that geometry matters more than estimating an extra degree of uncertainty. Investigate whether extra reach changes the importance of a target in otherwise unchanged selectors. This is a direct ablation of omega. The reference for the distance is [Bhusal et al.](https://arxiv.org/abs/2611.13448).

## Frozen comparison

For each eligible training image j, count how many ordinary balls of radius r contain it, including its own. Denote this count by d_j. On the same undirected graph give each edge length (distance/r)³. Let t_j count how many points can reach j along a path of total length at most one, including j. The direct edge is itself a legal path, so t_j ≥ d_j ≥ 1. No labels or held-out inputs enter this step. Use the established tuned PC radius for each feature bank and one fixed exponent, 3, as in the earlier path study.

* Path ratio. Multiply the existing omega_j by t_j/d_j. Under a uniformly random first center the expected weighted direct coverage of j is (d_j/N)(t_j/d_j)=t_j/N. Thus the expected **initial** contribution is exactly the probability of path coverage. This identity is for ordinary ball coverage under a uniform first draw. It does not assert equality for a greedy choice, Gaussian kernel, or later selections.
* Inverse ratio. Multiply omega_j by d_j/t_j to suppress targets also accessible indirectly. This is a directional control. Both weights reduce to the parent on components where the two graphs agree.

Apply both to unit-weight ProbCover (empty and matched first 100), Gaussian MaxHerding (matched first 100), and the Fixed 50/50 mix (empty). Keep the actual kernel unchanged for these trials. Separately calculate path coverage using unit weight at the exact same radius. For the path control include and exclude self as separate comparisons. Replay previous paths wherever the archived radius agrees. Use the same five banks with Fixed mix and the same three primary banks in the direct comparisons as in PEER_DIVERSITY.md, the same clean/20–50% symmetric and asymmetric grid, the official fixed separately reported CIFAR-100N human vector aligned before indexing, and clean test targets. Use the identical validation ranking, advancement criteria, 1NN budgets 100–2,000 and primary comparison through 1,400. Freeze orders before evaluating.

## Results and reproduction

More targets can be reached indirectly. The degree increased for 31.4% on CIFAR-100 BYOL, 26.3% on SimCLR, and 32.6% on ImageNet50. The effect on accuracy was small or negative. Inverse path ratio won the validation comparison by worst-bank gain. Neither alternative qualified for MLP.

| Rule on Fixed mix | Clean 1NN vs. three | Symmetric 20–50% | Asymmetric 20–50% | Human labels |
|---|---:|---:|---:|---:|
| Path ratio | 37/42 +0.634 | 68/168 −0.321 | 93/168 +0.132 | 23/28 +0.339 |
| Inverse path ratio | 32/42 +0.604 | 63/168 −0.281 | 87/168 −0.065 | 7/28 +0.051 |

Both had lower mean clean accuracy than Fixed mix. The [direct controls](route_direct_summary.csv) show that neither weight is a consistent improvement on the plain selectors. On MaxHerding they won 17 and 12 of 42, respectively. On ordinary ProbCover they won 9 and 8 of 42. Directly switching to the path graph with unit weights produced 6/42 clean wins against the three with the diagonal included and 5/42 without it. The [path controls](path_control_summary.csv) use the same radius as the current comparison. Where the earlier graph used that radius, order and label memberships were reproduced exactly.

~~~sh
for bank in byol simclr imagenet50 barlow moco; do
    python path_importance.py "$bank"
    python peer_diversity.py route "$bank"
done
for bank in byol simclr imagenet50; do python peer_diversity.py route direct "$bank"; done
for phase in lock valid test; do python peer_diversity.py route "$phase"; done
python peer_trials.py route
python path_control.py
~~~
