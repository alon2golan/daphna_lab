# Are there two distinct chances to replace the nearest label?

The [single-chance experiment](AVAILABLE.md) reduced conflicting nearby annotations. In the frozen mix-start comparison the MLP improved on 17/18 synthetic checkpoints but the 1NN classifier lost 0.69 points on average. A candidate needs an advantage over the references, and it needs to be clear which component produced it.

## Plan before selection

Use the existing strictly closer ProbCover rule. At every 100-label boundary, for each unlabeled target j, d counts the images in its fixed ball including itself. Exactly m of those are closer than its nearest labeled sample. D counts how many of its 13 other nearest training neighbors receive a provisional label that differs from this sample's observed label. As before, predict provisional classes with cosine similarity to normalized sums of the currently labeled examples in each observed class. The selector has no access to hidden annotations, noise rates or test features.

* Disagreement gives j weight D. One chance is the preceding Available fraction weight D m/d.
* Two chances (primary). Use D m(m−1)/(d(d−1)) for covered targets. This replaces one chance by the probability that **both** members of a uniformly drawn pair without replacement could improve j's nearest distance. It reduces the priority of a correction where no other image could corroborate that correction. The actual selector still labels one image per greedy choice. The probability concerns distance only. No claim is made about correctness of the labels or independent errors.
* Uncovered only. Give j weight D before first coverage and zero forever afterwards. This is ordinary ProbCover with just the target weight changed. Compare also against ordinary unit weights. Confirm exact order against archived pc_target wherever available.

All three weights equal D when no selected image is in the ball, including an isolated singleton. For the two-chance rule, a covered unlabeled target must have at least two images in its ball, itself and at least one selected image. Freeze weights per batch, break ties by pool order and keep the same eligibility as the earlier study. If a weighted batch cannot be filled, use the usual unit fallback on remaining eligible targets. The uncovered-only control uses ordinary ProbCover's uncovered-only fallback. Retain all observed labels and never relabel.

Run each with ordinary ProbCover's first 100 and with the previous fixed 50/50 mix first 100. Compare within each start and to the unmodified references independently. The warm start is an ablation. No switching by bank, condition or budget. Replay both one-chance and disagreement parents. Use the fine fixed radii in AVAILABLE.md, all five banks, clean and synthetic symmetric and asymmetric 20–50%, with the fixed official CIFAR-100N human labels reported separately in each CIFAR bank. Check the full clean training vector before subsetting and always use clean test labels. Use 100–1,400 in steps of 100 as primary, with extended 1NN curves through 2,000.

Lock orders before test scoring. Measure clean-validation 1NN and prototype scores for both synthetic families, fixed human and clean data, separately from test. Use the identical matched 300-epoch CPU MLP for both new rules and both starts at 400, 800 and 1,400 in the three primary banks for 20% and 50% symmetric and, separately, the two human-label banks. Use the strongest of MaxHerding, U-Herding (full and published) and the fixed ProbCover series at each budget, then include NPC separately. A clean or noisy lead requires at least 12/14 strict wins and +0.5 points in each primary bank and applicable noise level. Previously examined test settings make this exploratory.

## Result

The original Disagreement and Available fraction orders matched. The lock covers 392 histories with digest d93b1156ccc90e74a9d1629449bc9179503f2f4e2f880eaccfd106d0261daabf. The 7,840 1NN rows include Barlow Twins and MoCo. All numbers below use only the three primary banks and a single annotation draw, with a separate fixed human condition on the two CIFAR banks. Wins are strict against the strongest reference at each budget, and averages are percentage points. The MLP screen has just two synthetic noise rates and three budgets per bank. In this screen published U-Herding uses the rerun order, which differs from the archive on ImageNet50 symmetric 50% from 800 labels.

| Choice | Clean 1NN | Symmetric 1NN | Asymmetric 1NN | Human 1NN | Symmetric MLP | Human MLP |
|---|---:|---:|---:|---:|---:|---:|
| Two chances | 7/42 −1.51 | 141/168 +2.33 | 115/168 +1.11 | 25/28 +1.41 | 4/18 −1.07 | 3/6 +0.14 |
| Uncovered only | 6/42 −1.69 | 129/168 +1.48 | 117/168 +0.74 | 23/28 +0.56 | 3/18 −1.21 | 2/6 −0.07 |
| Mix start · two chances | 9/42 −1.38 | 147/168 +2.58 | 109/168 +1.06 | 27/28 +1.30 | 7/18 −0.83 | 2/6 −0.45 |
| Mix start · uncovered only | 5/42 −1.53 | 145/168 +1.96 | 80/168 +0.20 | 26/28 +0.85 | 3/18 −1.17 | 3/6 −0.28 |

The stricter test discards useful corrections. Mix start · two chances beats Mix start · available in just 29/168 symmetric 1NN comparisons (−0.54 points). On the 18 MLP points the two reach −0.83 and −0.66 against references. Under ordinary ProbCover, Uncovered only improves on unit weights in 147/168 symmetric 1NN cells (+2.83), but the reference advantage falls away with MLP. Keep the simpler prior. [Scores](two_chances_summary.csv) and [MLP checks](two_chances_mlp_summary.csv) include the individual controls.

## Reproduction

Use one thread per process in this directory. The human vector SHA-256 is fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319.

    for b in byol simclr barlow moco; do python two_chances.py "$b"; done
    for i in 0 1 2; do python two_chances.py imagenet50 "$i"; done
    python two_chances.py lock
    for b in byol simclr barlow moco imagenet50; do python two_chances_score.py "$b"; done
    python two_chances_score.py report
    for b in byol simclr imagenet50; do python two_chances_cpu.py "$b"; done
    python two_chances_cpu.py report
