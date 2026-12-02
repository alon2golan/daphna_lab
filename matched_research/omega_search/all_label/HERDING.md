# All-purchased-label herding

All four arms use the same seed-0 frozen BYOL features, the original 45,000-image eligible pool and batch size 100. For each candidate i, target j and currently purchased or batch-selected set L, define K(j,i) = exp(−||z_j−z_i||²) on unit features, and c_j = max over l in L of K(j,l), or zero at the start. Greedily buy the candidate maximizing Σ_j ω_j max(0,K(j,i)−c_j). Update coverage after every choice. Weights stay fixed inside the batch. All arms start with uniform weights and the identical first 100 rows.

| Method ID | Target weight |
|---|---|
| maxherding | 1 |
| uherding | 1 − (largest calibrated class probability − second largest); this is the lab’s fixed-bandwidth implementation |
| js | 1 + graph-weighted mean JS divergence of the target's one-step class prediction against neighboring predictions, divided by ln 2 |
| bootstrap | 1 + u, where u is the probability that the predicted nearest observed class changes when the nearest purchased anchor is dropped and the remaining anchors are resampled |

For m acquired anchors, sort their observed labels nearest-first as y₁,…,yₘ. The exact bootstrap risk is u = Σ from k=1 to m−1 of [((m−k)/(m−1))^m − ((m−k−1)/(m−1))^m] × 1[yₖ₊₁ ≠ y₁]. The score reads only the purchased observations. It does not remove an observation from model training.

The native 300-epoch MLP fits **every purchased label** using the pinned herding trainer. The evaluator independently verifies the exact ordered fit membership, absence of soft examples, expected optimization steps and all 10,000 clean test predictions. Native checkpoint selection uses the baseline's fixed 5,000 clean validation images. The second readout is cosine 1NN on all purchased labels. Human annotations are the official fixed CIFAR-100N vector in full-bank order; the aligned clean vector is validated before subsetting. CIFAR-100N is distinct from every synthetic rate.

There are 800 complete fitted checkpoints across four arms, ten conditions and twenty budgets (100–2,000 in steps of 100). `herding_paired.csv` gives each accuracy and paired difference; `herding_summary.csv` gives means and wins per condition for all twenty checkpoints, the requested 400–2,000 window and the five primary checkpoints. Budget 100 is identical by design. The results cover one seed on one feature bank.

At the five primary budgets (400/800/1200/1600/2000), across all ten conditions the additive weight gained 0.401 points over MaxHerding (34 wins, 2 ties, 14 losses) and 0.333 over base JS (37/50 wins) on the native MLP. Against the lab's U-Herding it averaged −0.078 points with 20/50 wins. The 1NN differences were +0.453 (38/50), +0.514 (43/50, 2 ties) and +0.408 (41/50) respectively.

To reproduce these tables from the verified native archive export, run `python matched_research/omega_search/all_label/herding_pairs.py`. The original diagnostics are in `../export.py` and `../grid_fill/herding.py`.
