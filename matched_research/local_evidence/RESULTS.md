# Local covariance for NPC class prototypes

The supported result is a low-budget change to the classifier used after NPC acquisition. On CIFAR-100 BYOL with 100–400 labels, downweighting directions in which nearby training examples disagree improved all 28 paired budget/noise means relative to using global covariance. Improvement was largest and most consistent under symmetric noise. The original 400–2,000-label study missed its one-percentage-point average hurdle for the local component.

## What changed

Run the released NPC acquisition and LowBudgetAUM detector. On exactly the same retained noisy labels, replace the final linear classifier with one unit prototype per observed class. Map a nonnegative BYOL vector to its square-root activation distribution, center it, apply a fractional covariance transform, then normalize. Average these transformed examples by observed class and take the highest cosine score. The closest control differs in precisely one line. It estimates covariance from the entire training distribution. The candidate estimates it from residuals to each training image's 13-neighbor mean. All test images are predicted independently. The [complete pseudocode](../../vast_herding_dashboard_20261120/NPC_PAIRED_METHODS.md) gives the reference, formulas, example and prior work.

## Fresh acquisition seeds

Each entry is a mean accuracy or a paired difference in percentage points. A setting is one budget and one noise condition, averaged over its three matched seeds. Budgets within a trajectory overlap. These studies share one representation, one dataset, and the same 10,000 test images that were used during method development. Only acquisition and annotation draws are fresh.

| Grid | Candidate accuracy | vs. NPC | vs. Weighted NPC | vs. 1NN | vs. matched global covariance | Wins vs. global | Gains ≥1 vs. global |
|---|---:|---:|---:|---:|---:|---:|---:|
| 100–400, symmetric 30/40/50%, seeds 80–82 (predeclared primary) | 36.20% | +8.61 | +8.16 | +3.93 | **+1.38** | 12/12 | 11/12 |
| 100–400, all seven settings, seeds 80–82 | 37.51% | +7.72 | +7.92 | +3.05 | **+1.14** | 28/28 | 19/28 |
| 400–2,000, all seven settings, seeds 77–79 | 51.09% | +7.09 | +7.38 | +5.07 | **+0.52** | 27/35 | 5/35 |

The low-budget primary grid was specified after observing the large-budget results and before opening any low-budget readout on seeds 80–82. The three primary seed means were +1.53, +1.40 and +1.19 pp. Local beat global in all 36 individual seed/budget/noise pairs (range +0.50 to +2.09 pp). The 12 low-budget asymmetric cells averaged +0.97 pp and the four clean cells +0.97 pp. In the broad grid the three seed means were +0.57, +0.51 and +0.47 pp. The broad clean-only mean favored global covariance by 0.13 pp.

| Low-budget symmetric noise | 100 | 200 | 300 | 400 |
|---|---:|---:|---:|---:|
| 30% | +1.38 | +1.66 | +1.31 | +1.26 |
| 40% | +1.42 | +1.65 | +1.41 | +1.11 |
| 50% | +0.87 | +1.27 | +1.58 | +1.59 |

**What accounts for the gains.** Without the square-root map, local versus global covariance still gained +1.31 pp and won 12/12 primary settings. Adding the square root to an existing local-metric prototype gained +0.59 pp on these settings. The corresponding controlled change to local covariance on the published Weighted NPC acquisition gained +1.44 pp, with 12/12 wins and 11/12 gains of at least one point. On that acquisition the broad gain was +0.48 pp. These transfer comparisons hold Weighted NPC's labels and AUM masks fixed within each pair. Cross-acquisition comparisons answer a separate end-to-end question.

**Published readout controls.** On identical retained NPC labels the full candidate gained +5.32 pp over SimpleShot CL2N and +6.61 over Hu et al.’s inductive PT+NCM on the primary low-budget grid. On the broad grid the gains were +4.35 and +4.62 pp respectively. The head’s advantage over NPC combines the prototype decision and the feature transform. The local covariance comparison above isolates the proposed geometric change.

## Alternative hypotheses

* Changing only the feature transform of NPC's original 500-epoch linear classifier gained +0.16 pp (28/35 wins, zero ≥1 pp) on the broad grid. Replaying unmodified NPC reproduced all 105 original model and prediction hashes.
* Rival-margin recentering beat unweighted recentering by +0.16 pp, but trailed unmodified 1NN by 1.28 pp and lost all 35 comparisons against it.
* Inverse-degree NPC, the acquisition rule that gives each new covered target credit 1/d, lost 2.55 pp against NPC and won 2/35 broad settings using the original classifier.
* Degree-weighted NPC, with credit d, gained 0.14 pp on seed 71 across 15 development cells. On its predeclared 800–2,000-label noisy confirmation it lost 0.90 pp against released NPC (3/24 wins) and 0.46 pp against released Weighted NPC (7/24 wins). Across the entire 35-cell grid it lost 0.79 pp against NPC (6/35 wins). The pilot effect failed to replicate.

[Protocol](PROTOCOL.md) · [Raw pilot scores](pilots/scores) · [All fresh prediction and run hashes](evidence) · [Reproduction](REPRODUCE.md)
