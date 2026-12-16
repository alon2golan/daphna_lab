# Count representatives or estimate a chance?

A one-component test against MaxHerding, ProbCover and the existing three-ball shared-vote kernel. Keep each gain, full-pool eligibility and label handling. Apply the same target weight function to each. Use the saved parent first 100 of MaxHerding and ProbCover to isolate the change with the historical archives. Start shared votes from zero and reproduce the whole Positive square trajectory. The current selected set includes pending images. Use no labels during acquisition. Repeat the paired official CIFAR-100N evaluation for every CIFAR feature bank after checking the complete clean vector. Reuse the same orders on all observed labels. Evaluate against original clean targets.

For target j let p_s = max(0,z_s dot z_j)^2 for each earlier selection s in the original graph coordinates. A value between zero and one represents the strength of a match. This is a model of overlap and has no guarantee of probability calibration. Let m = sum of p_s. Only how these overlaps enter the target weight changes.

* Positive square is the earlier 1/(1+m). It counts each selected image fractionally.
* Poisson share is (1−exp(−m))/m, or 1 when m=0. Assume a Poisson number X of representatives with mean m. The expected share of a vote left for one more representative is E[1/(1+X)]. Since 1/(1+x) is the integral of t^x from 0 to 1, integrating exp(m(t−1)) gives the formula. It gives more weight to partly represented targets than Positive square.
* Independent matches uses the product of all 1−p_s. Under independent Bernoulli matches this is the chance no one represents j.
* Common threshold uses 1−max_s p_s. If the same uniform random threshold is used for every match for j, this is the chance no one represents it.

All four start at 1 and can only decrease after every choice. The cached lazy greedy score remains an upper bound. Round weights to the same 1e−5 resolution. Compare to unit on the original kernels and Positive square on all three. Use the same clean 1NN endpoint as before over 100–1,400 in steps of 100, plus full curves to 2,000, synthetic 20–50% and fixed human noise separately. Before scoring tests, compare the three new rules against Positive square on training validation data. Rank each rule on the shared kernel by its smallest mean clean validation improvement over the three primary banks, averaged over budgets and over 1NN and class means. Check the winner under the fixed MLP even for a negative validation screen. This is still an exploratory comparison. The training validation data and test curves have both informed past studies.

Before evaluating any validation or test set, the original 1e−5 rounding made *every* remaining candidate gain zero under independent matches, on all three ProbCover runs. Aborted those launches. Preserve full float64 precision for that rule only across all kernels. This keeps the same formula and avoids arbitrary late selections by index. Require strictly positive gains for every newly chosen center.

All 36 trajectories were frozen under SHA-256 611ce018cd84d5a2ee392c3a1071084cdb7ef974bb77e484585fa68c114fcd9a before the training validation screen. Poisson share won that screen among the three candidates. Its joint 1NN and class-mean change relative to Positive square was −0.061 points on BYOL, −0.026 on SimCLR and −0.134 on ImageNet50. Neither of the other two probability models helped on any bank. Send Poisson share to MLP as planned.

After the main results, transfer Poisson share on shared votes unchanged to Barlow Twins and MoCo. Include the entire synthetic grid and human annotations, as with the primary CIFAR banks. These encoders have been used for previous studies. Compare full-pool U-Herding there because published U trajectories are unavailable.

## Outcome

Open [coverherding ablation](http://127.0.0.1:18510/coverherding-ablation) → **Ball weights → Shared votes → Scorecard**. For the pure weight changes select MaxHerding or ProbCover. For the companion negative study select **Ball agreement**. Code and evaluation use the fixed training annotations and the original clean test labels. Synthetic rates share the same annotation array per setting. The human vector is verified separately before subsetting.

Each result shows strict wins across 100–1,400 labels in steps of 100, with mean change in accuracy points. The best reference per budget includes MaxHerding, full-pool U-Herding, published U-Herding when available, and the fixed ProbCover controls. Each classifier gets its own best control. The extra encoders lack published U-Herding.

| Clean bank | Poisson share with shared votes vs best, 1NN | vs Positive square, 1NN | Validation vs best, 1NN | MLP vs best |
|---|---|---|---|---|
| CIFAR-100 BYOL | 14/14 +0.64 | 10/14 +0.06 | 12/14 +0.57 | 7/14 −0.01 |
| CIFAR-100 SimCLR | 13/14 +0.65 | 9/14 +0.02 | 13/14 +0.51 | 10/14 +0.48 |
| ImageNet50 BYOL | 13/14 +0.51 | 5/14 −0.11 | 14/14 +0.50 | 0/14 −1.69 |
| CIFAR-100 Barlow Twins | 10/14 +0.24 | 3/14 −0.11 | — | — |
| CIFAR-100 MoCo | 10/14 +0.33 | 9/14 −0.01 | — | — |

**What accounts for the improvement?** On the primary banks, with 1NN the complete rule won 40/42 (+0.60) against the three families. It won 42/42 (+3.16) against MaxHerding, 42/42 (+3.85) against full-pool U-Herding, 42/42 (+4.35) against published U-Herding and 40/42 (+0.74) against swept fixed-radius ProbCover. Including AUM-retained 1NN NPC gave 40/42 (+0.53). Adding seven PC radii to the original comparison, taking the strongest at every budget, gave 37/42 (+0.46). The separate extended comparison gave 34/42 (+0.24).

| Poisson share inserted into | Clean 1NN vs parent | vs strongest of three |
|---|---|---|
| MaxHerding | 24/42 +0.13 | 1/42 −2.43 |
| ProbCover | 15/42 −0.21 | 11/42 −0.35 |
| Shared votes, replacing Positive square | 24/42 −0.01 | 40/42 +0.60 |

The support-count change itself does not explain the gain. The known Positive square already won 39/42 (+0.61) with the same classifier. Independent matches and Common threshold each won 5/42 with shared votes, showing that suppressing all partly covered regions is harmful here. Direct transfer to the paper methods failed. The MLP comparison won only 17/42 (−0.41). No general SOTA inference follows from this exploratory screen.

**Noise.** On the primary three banks with 1NN the shared rule won 70/168 (−0.28) on symmetric 20–50% and 80/168 (−0.05) on asymmetric 20–50%. On the two fixed human CIFAR-100N banks it won 19/28 (+0.30) for 1NN and 6/28 (−0.78) for MLP. These comparisons keep the same three reference families.

**Robustness.** [Paired image resampling](chance_intervals.csv) uses 2,000 replicates per bank, stratified by the clean test class. Every image keeps all budgets and selectors together. Reselecting the strongest reference at each budget inside each replicate gave 95% ranges in points of +0.29 to +0.92 on BYOL, +0.20 to +1.05 on SimCLR and −0.23 to +1.10 on ImageNet50. These ranges are descriptive. They exclude variability from the training pool and from past model search. Reusing the training validation split gives a second view of the data already used in model selection.

## Reproduction

Under the same frozen artifacts as [the previous study](CONSENSUS.md) and [ball agreement](BALL_REPAIR.md), use one BLAS thread per worker. No GPU is needed for the pinned CPU reference.

    export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    for b in byol simclr imagenet50
    do
        python cover_chance.py "$b"
    done
    python cover_chance.py lock
    python cover_chance_score.py valid
    python cover_chance_score.py test
    for b in byol simclr imagenet50
    do
        python cover_chance_score.py "$b" 0 2
        python cover_chance_score.py "$b" 1 2
    done
    python cover_chance_score.py mlp
    python chance_transfer.py barlow moco lock report
    python chance_intervals.py
    python test_cover_chance.py
    python ../../../vast_herding_dashboard_20261120/test_cover_chance_panel.py

[All 6,960 primary checkpoints](cover_chance_trials.csv), [extra encoders](chance_transfer_trials.csv), [MLP](cover_chance_mlp.csv) and [comparison rows](cover_chance_summary.csv) are included. The two additional orders have digest 30199a90e32dae779d762bdbd0667662e2ee2c452b95f43608a3ae86b7655c33.

The [disjoint-pool check](HALF_POOL.md) rebuilds all 13 selectors on both halves of each primary training bank. The full-pool comparison against the same shared kernel with unit weights is 27/42 (+0.21) on clean 1NN. It contributes +0.77 on BYOL and +0.26 on SimCLR, while on ImageNet50 the unweighted kernel is stronger by 0.39 points. These estimates separate the effect of weighting from the full change to the coverage function.
