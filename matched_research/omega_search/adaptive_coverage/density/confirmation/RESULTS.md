# Independent perturbation of labels and neural heads

All 400 preregistered native fits finished. Across the 100 paired cells, square-root density gained 0.145 percentage points over MaxHerding and lost to both other controls on the original neural classifier. Head/draw replication 101 gave +0.321 against Max, and replication 202 gave −0.031. At 50% noise the mean was +1.176 on asymmetric and +0.908 on symmetric. On CIFAR-100N it was +0.209. The full setting breakdown is available from `python summarize.py`.

| Reference | Native MLP, all 100 | MLP 400 and 800 (40) | MLP 1,200–2,000 (60) | Cosine 1NN, all 100 | 1NN unique histories (90) |
|---|---:|---:|---:|---:|---:|
| MaxHerding | +0.145 (52 wins) | +0.827 (30) | −0.310 (22) | +0.299 (68) | +0.269 (59) |
| Lab fixed-bandwidth U | −0.373 (35) | +0.408 (21) | −0.894 (14) | +0.176 (54, 1 tie) | +0.102 (45, 1 tie) |
| Original 1+u | −0.114 (42) | +0.493 (27) | −0.518 (15) | −0.207 (43) | −0.268 (35) |

Independent CPU 1NN matched the native result at every one of the 400 checkpoints. The unique-history column counts each fixed clean or human acquisition pair once. Training changed the native neural results between head seeds even when acquisitions stayed fixed. Synthetic annotation draw and head seed change together, on the same pool.

## Error profile after selection

The four test-feature bins from the original diagnostic use all 10,000 test images. Each entry is the within-bin percentage-point difference for square root versus Max, averaged over the 20 condition–seed settings and each indicated budget.

| Native classifier budget | No eligible neighbor | 1–3 | 4–23 | 24+ | All images |
|---|---:|---:|---:|---:|---:|
| 400 and 800 | −0.40 | −0.57 | +1.36 | +4.52 | +0.83 |
| 1,200, 1,600 and 2,000 | −1.78 | −1.84 | +0.37 | +3.97 | −0.31 |

The two sparsest groups contain 63.3% of the test images. In nine noisy conditions, purchased annotation error averaged 34.1% versus Max’s 34.7% at the early budgets, and 34.2% versus 35.2% later. These diagnostics were calculated from stored purchases and predictions after the selections. Slurm 32754319 ran the 80 trajectories, 32755219 measured the strata, 32756620 independently replayed both complete 1NN folds, and 32757397 verified the final export. Every neural checkpoint was audited for its actual training seed, training membership and original test count.
