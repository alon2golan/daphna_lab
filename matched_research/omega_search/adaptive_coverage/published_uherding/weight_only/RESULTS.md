# One target-weight change in the released U-Herding selector

Across the original 50 paired native checkpoints, replacing the released margin with remaining neighborhood support gained **+1.41 accuracy points** over the released method (40/50 wins) and **+3.69** over the same selector with uniform weights (47/50). Support won against both simultaneously in 40/50 cells. It met the prespecified condition-level requirement against both controls in **8/10 settings**, including clean, official human and all asymmetric rates. This qualified both the asymmetric family and the broad clean-plus-six criterion for full evaluation. [Frozen experiment](PROTOCOL.md) · [Five-budget archive](five_budget_accuracy.csv)

| Native setting | Support minus released margin | Wins / 5 | Support minus unit | Wins / 5 |
|---|---:|---:|---:|---:|
| Clean | +0.57 | 4 | +3.56 | 5 |
| Symmetric 20% | −0.86 | 0 | +2.93 | 4 |
| Symmetric 30% | +0.52 | 3 | +5.25 | 4 |
| Symmetric 40% | +2.43 | 5 | +6.66 | 5 |
| Symmetric 50% | +2.95 | 4 | +5.95 | 4 |
| Asymmetric 20% | +1.25 | 5 | +3.10 | 5 |
| Asymmetric 30% | +1.13 | 4 | +2.90 | 5 |
| Asymmetric 40% | +2.63 | 5 | +1.97 | 5 |
| Asymmetric 50% | +2.39 | 5 | +2.06 | 5 |
| Official CIFAR-100N | +1.07 | 5 | +2.59 | 5 |

The candidate changes only the effective per-target weight in the authors’ greedy source. At each batch let R contain the purchased points and the original sampled candidates. Mark a point open if it is outside every purchased point's 0.65-radius neighborhood. Each eligible target's weight counts the open points inside its own neighborhood, with both endpoints restricted to R. The margin, unit and support controls use the same cold start, subsampling rule, adaptive Gaussian bandwidth, inference and all-purchased-label native classifier. A restored non-empty margin round reproduced all 35,000 ordered candidates and all 100 purchases exactly. Independently recomputed clean and human support orders matched at all 20 batches. [Order audit](acquisition_audit.csv) · [Cross-device distance audit](bandwidth_audit.csv)

At these five native budgets the candidate averaged −0.40 versus published plain ProbCover (22/50 wins) and +0.07 versus full-pool fixed-bandwidth H (29/50). These are complete selector comparisons with different cold starts and kernel conventions. Secondary cosine 1NN over the 17 scored budgets gained +2.03 over released margin (161/170 wins) and +2.84 over matched unit (170/170). The experiment uses a single 45k pool and one original annotation vector per setting. [All paired cells](paired_cells.csv) · [Five-budget summaries](paired_summary.csv) · [Full-grid reporting plan](FULL_GRID.md)

Paired 95% test-image intervals across the ten original conditions were +1.41 [1.14, 1.67] against the released margin and +3.69 [3.39, 4.00] against unit. Within asymmetric noise, the corresponding gains were +1.85 [1.43, 2.27] and +2.51 [2.04, 2.98]. On clean data, support gained +0.57 [0.10, 1.04] over the paper margin. These intervals vary test images while holding the annotation draws, purchases and fitted heads fixed. [Test-image intervals](test_intervals.csv)
