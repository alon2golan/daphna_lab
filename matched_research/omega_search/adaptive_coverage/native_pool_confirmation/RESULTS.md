# Native outcomes on the held-out 40k pools

All 500 originally frozen fits and all 100 separately registered inner-placement fits completed. The table covers ten conditions × five budgets × two pools. Each mean is a percentage-point difference on the same clean 10,000-image test set. Joint wins require improvement over all three references at that same pool, condition and budget.

| Candidate | vs MaxHerding (wins/100) | vs lab U-Herding (wins/100) | vs original 1+u (wins/100) | Joint wins/100 |
|---|---:|---:|---:|---:|
| Plain uncovered support H | +0.536 (61) | +0.047 (47) | +0.390 (63) | 40 |
| Center placement H(1+u) | +0.486 (63) | −0.004 (43) | +0.339 (60) | 35 |
| Neighbor placement | +0.536 (68) | +0.046 (42) | +0.390 (63) | 40 |

Neighbor placement minus center was +0.050 pp with 60/100 strict wins. Neighbor placement minus H was −0.001 pp with 52/100 strict wins. The required mean +0.50 pp and four simultaneous wins across five budgets against all three references did not repeat in the same condition on both pools for any candidate. Asymmetric 40% illustrates the split. Neighbor placement gained +1.31/+1.51/+1.99 vs Max/U/old with 5/5 simultaneous wins on the first pool, then lost −1.56/−0.98/−1.28 with 0/5 on the second.

Two limited findings deserve separate reading. Against its direct MaxHerding reference, neighbor placement improved clean accuracy at 5/5 budgets on each pool, by +1.044 and +0.978 pp. Clean improvements over original 1+u were +1.098 and +0.934 at 5/5 each. Clean gains over lab U were +0.444 and +0.788 at 4/5 each. Across all ten annotation conditions, the mean improvement concentrates at the smallest tested budget. At 400 labels, neighbor placement averaged +2.12/+1.93/+1.82 over Max/U/old. Across 800, 1,200, 1,600 and 2,000 labels those averages were +0.14/−0.43/+0.03. Plain H at 400 gained +2.20/+2.01/+1.90. The candidate's average over all five budgets cannot be carried over to larger budgets alone.

The two subpools share 35,576 of 40,000 rows and a test set. Synthetic draws differ by subpool. Human annotations repeat the same official vector. Full raw observations appear in accuracy.csv and inner/accuracy.csv, and all per-condition pairings appear in summary.csv and inner/summary.csv. The separate from-empty paper ProbCover readout appears under probcover/.
