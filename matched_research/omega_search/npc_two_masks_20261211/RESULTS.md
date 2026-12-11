# Averaging the two existing AUM coverage decisions

Both arms start from the released NPC code. They share the same 45,000 eligible CIFAR-100 BYOL features, per-image annotations, seed, radius, two AUM fits and original filtered 500-epoch classifier. Only the next batch's acquisition score changes. A target's contribution is the fraction of the two masks under which it still lacks a reliable center. Ordinary NPC uses only the outer mask. The first 100 indices, observed labels, retained mask and all three readouts matched the reference. Substituting identical masks reproduced the real second batch exactly in all six trajectories.

Each cell gives strict wins over 14 budgets (100 through 1,400) and the mean difference in test accuracy, in percentage points. The third column of comparisons uses the highest score of NPC, Weighted NPC and plain ProbCover with the same AUM classifier at each budget.

| Labels | vs ordinary NPC | vs Weighted NPC | vs strongest |
|---|---:|---:|---:|
| Clean | 6/14, −0.31 | 7/14, −0.16 | 3/14, −0.89 |
| Symmetric 20% | 12/14, +0.93 | 6/14, +0.25 | 6/14, −0.18 |
| Symmetric 30% | 13/14, +1.18 | 10/14, +0.39 | 10/14, +0.30 |
| Symmetric 40% | 11/14, +0.81 | 10/14, +0.84 | 9/14, +0.42 |
| Symmetric 50% | 10/14, +0.38 | 12/14, +2.28 | 10/14, +0.33 |
| CIFAR-100N human | 7/14, +0.06 | 5/14, −0.28 | 0/14, −1.42 |

Across the four synthetic rates the candidate beat ordinary NPC in 46/56 comparisons (+0.82 pp), Weighted NPC in 38/56 (+0.94), and the strongest available reference in 35/56 (+0.21). None of the four rates met the preregistered strongest-control threshold of 12 wins and +0.50 pp. With raw all-label cosine 1NN the corresponding ordinary-NPC and strongest-control differences were +0.25 and +0.17 pp. The 56 comparisons come from four nested-budget trajectories on one seed. Human annotations are scored separately.

**Why this score has a coverage interpretation.** Fix the two masks and the graph at the start of a batch. Let $B(S)$ be the union of radius balls around a set of centers $S$. For new images $S$, define $F(S)=(|B(S)\setminus B(E)|+|B(S)\setminus B(I)|)/2$. Adding one image increases $F$ by exactly the implemented score. A target covered by an earlier batch member earns zero on later picks. This makes $F$ a nonnegative weighted coverage function with diminishing returns. For 100 picks, greedy achieves at least $1-(1-1/100)^{100}$ of the best attainable $F$ for those masks. The guarantee concerns coverage within a batch. Classification accuracy remains an empirical outcome. [Greedy coverage bound](https://doi.org/10.1007/BF01588971) · [Released NPC selector](https://github.com/nettashafir/active_learning_with_label_noise/blob/733651bb0943a96392895103eb2ffc4e99a7c7d1/deep-al/pycls/al/npc.py)

There are 336 verified method checkpoints and 1,008 paired contrasts. [Matched accuracies](accuracy.csv) · [All paired differences](paired.csv) · [Exact intervention and replication criterion](PROTOCOL.md)
