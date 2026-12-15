# Which neighbors may receive a shared vote?

The results below use the earlier radius grid. Use the [updated comparison](GRID.md) for the stronger ProbCover control.

Keep each original radius and the entire fixed shared-vote selector. Change one binary matrix, the list of eligible vote recipients. Each image splits one vote among its recipients. Previously t sends to j if t is in j's 13-neighbor list. This favors images with few incoming links. The primary alternative is to require the relationship to be mutual. Two further controls accept either direction, or reverse the arrow so that t gives to its own neighbors. Include self in all cases so that no vote is lost. Test all three with and without the same graph-agreement factor. Reproduce the two original orders first. Use all five encoders and conditions including verified human annotations. Report the entire 14-budget clean comparison against all controls. The earlier tests and radius choices make this exploratory.

## Follow-up before checking the smaller pools

The mutual-link version with graph agreement has the highest number of strict clean wins against the three original references (62/70). Its mean gain is smaller than the original. Keep both. Test reciprocal links without any further changes on exactly the same seeds, 80% subsets, full reconstruction and all conditions as POOL.md. Compare against the matched subset parent. Run the unchanged CPU training loop for clean and official human annotations with all 14 budgets.

## Results

The reciprocal rule wins more often than the original shared rule but the mean gain is smaller. Per bank, each entry is the strict win count over 14 clean budgets and the average difference in percentage points. The three methods are ProbCover, MaxHerding and full-pool U-Herding. The first column also checks both ProbCover radii on CIFAR BYOL. The CPU loop uses the matched radius only. The final column compares just the 1NN score to matched ProbCover across five overlapping 80% training subsets. The subsets share their original clean test images.

| Bank | Clean 1NN vs. three | Also NPC and published U where available | Also six Fermat controls | CPU MLP vs. three | Average over smaller pools |
|---|---:|---:|---:|---:|---:|
| CIFAR BYOL | 7/14 −0.07 | 5/14 −0.25 | 1/14 −0.58 | 7/14 +0.19 | 3/5 +0.02 |
| CIFAR SimCLR | 14/14 +0.50 | 13/14 +0.45 | 11/14 +0.02 | 13/14 +0.51 | 5/5 +0.61 |
| CIFAR MoCo v2+ | 14/14 +0.45 | 7/14 −0.08 | 1/14 −0.67 | 10/14 +0.32 | 4/5 +0.18 |
| CIFAR Barlow Twins | 14/14 +0.53 | 14/14 +0.50 | 12/14 +0.22 | 13/14 +0.50 | 5/5 +0.28 |
| ImageNet50 BYOL | 13/14 +1.07 | 13/14 +1.07 | 13/14 +0.78 | 5/14 −0.50 | 5/5 +0.84 |

**All banks.** The reciprocal rule wins 62/70 at +0.49 pp against the three main 1NN references. This drops to 52/70 at +0.34 when adding the original NPC filter and published U where measured, then 38/70 at −0.05 when adding the six Fermat variants. MLP wins 48/70 at +0.20 against the three. The original directed shared rule still has a larger 1NN gain, especially on ImageNet50. The reciprocal rule improves on that rule only 27/70 times. These are complementary candidates.

**Noise.** Against the three original references on 1NN the reciprocal rule wins 134/280 at −0.14 pp for symmetric 20–50% and 170/280 at +0.20 pp for asymmetric 20–50%. The official, fixed human labels give 26/56 at +0.06 pp for 1NN and 20/56 at −0.36 pp for the CPU MLP. No clear generalization to noise.

**Uncertainty.** The paired 95% intervals vs. plain ProbCover on clean 1NN exclude zero on four feature banks. They cross zero on CIFAR BYOL. The graph factor over the reciprocal rule on its own adds +0.44 pp on ImageNet50 and +0.26 on Barlow Twins, but subtracts 0.11 on SimCLR and 0.08 on MoCo. See [intervals](mutual_intervals.csv). Adding and testing reciprocity came after looking at the original five-bank results. No independent discovery claim.

To reproduce, run first_path.py before links.py to populate the cached MoCo and Barlow graph coordinates. Run links.py and mutual_cpu.py per bank, then mutual_cpu.py report. Use pool_check.py --mutual with each bank and then with report. Run transfer_intervals.py --mutual and fermat_report.py. The held-fixed original smaller pool parents must replay exactly.
