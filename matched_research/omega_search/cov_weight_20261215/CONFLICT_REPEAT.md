# Do repeated label pairs explain the asymmetric failure?

Freeze one change to closer disagreement. Keep its ball graph, first 100 ordinary ProbCover selections, observed labels, cosine prototypes, peer list, directed closer test, greedy batches of 100 and test classifier. Use the original five-draw protocol radii of .650/.650/.850 and also check against the alternative fixed and seven-radius controls. No noise type, transition, rate, filtering, second annotation or extra classifier is used in selection.

A wrong nearest label can be replaced by choosing another nearby image. If two annotations repeatedly occur together even on very similar examples, another annotation from that group might reproduce the same ambiguity. Estimate repeatability from *different* pairs in the selected data. Build the undirected union of nearest-neighbor edges among labeled images, omitting self matches. Count each unordered pair of images once. Keep only edges whose observed endpoints disagree. Let n_ab count edges carrying labels a and b, and n_a their sum over b. If n_ab is positive, set r_ab=(n_ab−1)/max(1,n_a−1). Otherwise set r_ab=0. This is the fraction of other conflicts involving a that also involve b after withholding one a,b edge. A lone observation receives no discount. It estimates a repeat fraction, not a true corruption probability. The use of local label co-occurrences is motivated by [Zhu, Song and Liu (2021)](https://proceedings.mlr.press/v139/zhu21e.html). We do not infer a transition matrix.

A target j has nearest observed class a. For each of its 13 neighbors predicting b via the existing prototype classifier, the original vote is 1[b differs from a]. Multiply it by (1−r_ab) only when j is inside an existing labeled ball. Add the votes to obtain its new weight. Uncovered targets keep all their old votes. Use fixed-point rounding of the sum at five decimal places. Recompute each batch. If all weights become zero keep the original fallback.

Use 100–1,400 labels in steps of 100 as primary. Show through 2,000 for the original noise panel. Acquire and freeze one order per condition before evaluating. Use the same clean test annotations. Validate all 50,000 CIFAR training labels before indexing the fixed official human labels. Keep the human vector separate. Include clean and symmetric and asymmetric 20–50% for all three primary banks. Compare both variants to the matched ProbCover, the strongest of the three families, and separately with NPC. Primary diagnostic is gain over closer disagreement at 40–50% asymmetric noise per bank. To replace the existing weight, require a positive gain on each bank in that range and no loss exceeding 0.25 pp per bank on symmetric noise. The full target remains at least 12 strict wins and +0.5 points per bank and rate against the strongest of three.

Before reading the new scores, also apply the identical rule on the five existing locked annotation draws with CIFAR-100N shared exactly once. Freeze the paths before scoring them. The primary repeat endpoint averages each budget's paired change over the draws. Test change vs. the fixed parent on 40–50% asymmetric and the cost on symmetric. The five asymmetric draws do not have matching U-Herding. Restrict comparisons there to matched MaxHerding and ProbCover and name that limitation. They cannot establish the requested broader result. Single-draw results include all original controls.

## Decision

Retain **Closer disagreement** for symmetric noise under cosine 1NN. The extra discount changes the five-draw symmetric gain by only +0.116 points, and changes the original symmetric panel by −0.110. On the primary 40–50% asymmetric target it changes the mean by +0.014 on CIFAR-100 BYOL, −0.094 on CIFAR-100 SimCLR and −0.226 on ImageNet50 BYOL. It fails the criterion for replacing the simpler rule.

[Five-draw comparison](http://127.0.0.1:18510/coverherding-ablation?study=closer-pairs) · [Original controls](http://127.0.0.1:18510/coverherding-ablation?study=repeat-discount). Select Scorecard for the aggregate, individual settings and MLP check. Pseudocode gives the selector and example.

### Symmetric noise 20–50%

Choose the highest control within each draw and budget, then average the five paired differences at each of the 14 budgets per rate. Count strict wins and mean changes in percentage points. The controls include MaxHerding, full-pool and published U-Herding and ProbCover at the better of its previously fixed radii. The seven-radius check lets ProbCover use the best one separately at each budget and draw. CIFAR uses 0.550–0.700, ImageNet50 uses 0.775–0.925, both in steps of 0.025. These are retrospective checks on the same test sets.

| Bank | Closer disagreement | Repeat discount | Closer disagreement vs. seven radii | Repeat discount vs. seven radii |
|---|---:|---:|---:|---:|
| CIFAR-100 BYOL | 50/56 +4.245 | 50/56 +4.426 | 47/56 +3.362 | 46/56 +3.543 |
| CIFAR-100 SimCLR | 51/56 +2.301 | 51/56 +2.444 | 45/56 +1.777 | 47/56 +1.921 |
| ImageNet50 BYOL | 48/56 +4.401 | 48/56 +4.424 | 48/56 +4.225 | 48/56 +4.249 |
| All | 149/168 +3.649 | 149/168 +3.765 | 140/168 +3.121 | 141/168 +3.237 |

Closer disagreement beats the fixed comparison in 12 or 13 budgets in each of the 12 bank and rate pairs. Even against the seven-radius comparison it gains on average in all 60 bank, rate and draw combinations, with minimum +0.716. Omitting any one draw leaves 146–150 wins against the fixed controls and 138–144 against seven radii. Draws share images and nested budgets. The minimum is descriptive and is not a confidence bound.

### Limits

* With five asymmetric draws the available controls are MaxHerding and ProbCover. Closer disagreement wins 37/42 (+1.729) at 20%, 35/42 (+1.670) at 30%, 23/42 (+0.286) at 40% and 6/42 (−1.148) at 50%. Repeat discount wins 0/42 (−1.469) at 50%. No matched U-Herding or NPC trajectories are available for these five asymmetric draws. The original single draw includes both.
* On the original symmetric panel, adding AUM-retained NPC 1NN to the strongest three drops Closer disagreement to 52/168 (−2.667). These checks do not evaluate the original NPC linear classifier. The original clean comparison without NPC is 2/42 (−1.797).
* At the same 36 original symmetric checkpoints (400, 800 and 1,400), Closer disagreement against matched ProbCover wins 35/36 (+4.876) under 1NN and 1/36 (−2.583) with the lab MLP. Both CPU arms have 300 epochs. Repeat discount has no MLP scores.
* Both CIFAR-100N vectors match the official hash. Refitting U-Herding on the same labels changed 37 of the 56 ordered membership digests across the two U-Herding implementations and two encoders. All matching digests give identical scores. The maximum score change is 1.49 points. The reason for the order changes is unresolved. Each screen keeps its own control runs, and each counts human labels once. Closer disagreement wins 25/28 (+1.574) against the archived controls and 25/28 (+1.457) against refits. This is a sensitivity check on fixed human labels.

### Reproduction

Use the pinned caches, original CPU fitter outputs and noise package described in [the main study](README.md). The original and repeated locks start with 57efd990 and af495ccd, respectively. No selector needs a validation or test class. The official CIFAR-100N vector is checked against all 50,000 bank entries before indexing. The held-out test set always uses clean labels.

    for b in byol simclr imagenet50; do python radius_repeats.py "$b"; done
    python radius_repeats.py report
    for b in byol simclr imagenet50; do python conflict_repeat.py "$b"; done
    python conflict_grid.py base
    for b in byol simclr imagenet50; do python conflict_grid.py "$b"; done
    python conflict_grid.py extra
    python conflict_panel_export.py
    python test_conflict_repeat.py
    python ../../../vast_herding_dashboard_20261120/test_conflict_panel.py

The compact conflict_controls archives contain only eligible-pool indices from the earlier control runs. The paired CPU control file stores the corresponding scores and hashes. To refresh those archives from a full local run, use conflict_controls.py before evaluation. No human annotation arrays or feature vectors are included.
