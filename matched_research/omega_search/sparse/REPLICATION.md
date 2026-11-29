# Two 40,000-image confirmations

The primary question is whether the full-pool human-label result survives changing the eligible images. For each of the frozen seeds 20261207 and 20261208, sample 40,000 of the original 45,000 eligible CIFAR-100 training images without replacement. Sort the resulting native row IDs to preserve the original tie-break. All three arms share the first 100 native MaxHerding picks on that subpool. Their acquisition weights are 1, 1+u, and u, where u is the original conditional bootstrap disagreement. A zero-everywhere u falls back to uniform weighting. Evaluate native cosine 1NN on the same clean CIFAR-100 test set after each purchase of 100 annotations, up to 2,000.

**Primary endpoint.** On CIFAR-100N, average the paired 1NN percentage-point differences at 400, 800, 1,200, 1,600, and 2,000. The candidate must exceed MaxHerding by more than one point on average and exceed the matched 1+u control in **each** subpool. Report budget-by-budget differences and win counts. The clean and synthetic 20%, 30%, and 50% symmetric/asymmetric comparisons are secondary. No tuning uses the new outcomes.

The two pools share 35,576 of their 40,000 images (88.94%). Under human labels the risk-only trajectories share 67 of their first 100 purchased images and 983 of their final 2,000 (49.15%). Both share the fixed human annotations, archived synthetic noise vectors, feature bank and clean test set. This checks sensitivity to the eligible population. A replicated human-noise draw would require new annotations.

Array `32713501` uses two CPU workers. Its study folder is `sparse/replication_40000/<seed>/` on the cluster. Each split first verifies all 100 new choices and marginal gains on one later native dense human-risk acquisition at 400→500 labels. Every condition has its own MaxHerding observed labels and predictions, while MaxHerding reuses the identical label-independent indices within each split.

Run `python3 collect_replications.py replication_40000 replication_paired.csv` from the cluster study folder. Each exported row contains the three absolute 1NN accuracies and both paired differences for one budget, condition, and seed.

Both human-label subpools passed the prespecified primary endpoint. At 400/800/1,200/1,600/2,000 labels, seed 20261207 averaged +1.054 percentage points against MaxHerding (4/5 wins) and +0.308 against 1+u (4/5). Seed 20261208 averaged +1.040 against MaxHerding (5/5) and +0.220 against 1+u (3/5). `human_40k_paired.csv` contains every absolute accuracy and difference at all 20 measured budgets.

All secondary runs completed. On the three symmetric rates, the six split/rate mean gains ranged from +1.452 to +2.286 over MaxHerding and from +0.178 to +1.294 over 1+u. Clean data lost against MaxHerding in both pools (−0.176, −0.402), as did asymmetric noise at 50% (−0.954, −0.268). Asymmetric 20% and 30% improved in both pools. `all_40k_paired.csv` contains all 320 matched cells, including the primary human subset.

## Independent symmetric-noise draws on the original 45k

The same two CPU workers run a distinct experiment after their human and clean 40k conditions. Fix all 45,000 original eligible images and their first 100 native MaxHerding queries. Draw 30%, 40%, and 50% symmetric noise independently of the original seed using the archived label generator with seeds 20261215 and 20261216. Validate that seed 0 regenerates the available original 30% and 50% labels byte-for-byte. Each of the six vectors is shared across all three arms, all budgets, and saved with a SHA-256. The same seed is used across rates within a draw. Report both seeds and all five primary budgets. The original 45k clean and fixed human results apply unchanged to this study, with pointers to all three arms' existing artifacts. The separate folder is `fresh_symmetric_45000/<seed>`. Export using `python3 collect_replications.py fresh_symmetric_45000 noise_paired.csv --fresh-noise`.

Across the six noise settings and five primary budgets, risk-only averaged +2.065 percentage points over MaxHerding and +1.172 over the otherwise identical 1+u bootstrap rule. It won 28 of 30 comparisons against each. The two exceptions were both at 400 labels for the second seed, under 30% and 40% noise. At 50% symmetric noise, mean gains over MaxHerding were +1.670 and +1.798 across the two draws. Mean gains over 1+u were +0.982 and +1.092. `symmetric_45k_paired.csv` contains all 120 measured seed/rate/budget cells.

## Split-label broadcast JS confirmation

Freeze the three-step hard and soft broadcast rules, the native full-pool selector, and the multiplier `1 + JS(p,q)/log(2)`. In the direct control, both broadcasts see all acquired annotations. In the candidate, replay the existing deterministic 50:50 split within each successive 100-image acquisition batch (seed 20261129) and give disjoint halves to the original two broadcasts. Reuse the six full-pool symmetric annotation vectors from seeds 20261215/16 and match MaxHerding and risk-only by seed, condition, budget, and annotation hash. The primary endpoint is the five-budget paired mean difference from native broadcast JS and from MaxHerding at 400/800/1,200/1,600/2,000. Also compare with risk-only. Fixed clean and human controls share their respective annotation vectors across the two fresh seeds.

Slurm job `32714707` has two CPU workers. Each first recomputes the released raw weights and all 100 query positions/gains at 400→500 on original seed 0 for symmetric 30% or 50%. The split selections on that history are checked against both the original split archive and the dense RBF selector called with the recomputed split weights. The cluster subdirectory is `sparse/split_replication`. Run `collect_split.py split_replication split_fresh_paired.csv` to export all six matched settings; use `--fixed` for clean/human.

Both original-seed order checks passed. `split_fresh_paired.csv` has the 120 matched fresh-draw cells. Against native broadcast JS, the split rule averaged +0.554 percentage points at the 30 primary comparisons (23 wins, 1 tie). Against MaxHerding it averaged +0.552 (23 wins, 1 tie), and against risk-only it averaged −1.513 (0 wins, 1 tie). Across every 200–2,000-label checkpoint, split exceeded native broadcast JS in 88 of 114, with 1 tie and +0.542 points on average.

| Symmetric noise | Split − native JS, seed 20261215 | Split − native JS, seed 20261216 |
|---|---:|---:|
| 30% | +0.866 | +0.524 |
| 40% | +1.010 | −0.152 |
| 50% | +0.888 | +0.190 |

`split_fixed_paired.csv` has the 40 fixed clean and human-label control cells. Split JS averaged −0.090 points versus the native broadcast arm on clean data and +0.610 on CIFAR-100N. On CIFAR-100N, it gained +0.620 over MaxHerding and trailed risk-only by 0.544. Both workers completed successfully.
