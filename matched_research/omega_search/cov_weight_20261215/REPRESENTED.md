# Are nearby classes already represented?

Keep the coverage-first selector and change only its vote for a covered target. Run on the same train-only pools, reference radii, annotation draws, 100-image batches and cosine 1NN. Check each available setting through 2,000 labels, including the paired fixed human vector on each CIFAR feature bank. Primary summary through 1,400. Verify the same two rules at all 42 CPU checkpoints regardless of their first results.

Let C_j be the set of **distinct observed classes** among labeled images in target j's ball. Each of the 13 nearest other training images t gets a provisional class p(t) using normalized observed class sums. The missing-class vote counts how often p(t) is absent from C_j. Its weight divided by 13 is exactly the probability that a uniformly drawn neighbor proposes an unrepresented class. This is a frequency, with no assumption that the estimate is a calibrated probability of error. Uncovered targets get 13 votes. With one labeled point the rule equals coverage first.

As a simpler control, give an uncovered target 13 and a singly covered one its usual disagreement, then stop after any two local observations. This tests whether a limit on repeated coverage suffices. Keep the first 100 identical to ProbCover. As before, a candidate must be in a target's ball and closer than its previous nearest labeled image to claim a vote. Freeze the weights during each batch. Already chosen images are excluded.

## Result

On all 280 symmetric-noise 1NN comparisons, missing class wins 233 (+1.48 pp), the two-observation limit 226 (+0.97) and ordinary disagreement 239 (+3.55). Against the stronger of MaxHerding, full-pool U-Herding and both fixed PC radii, the two new rules respectively win 189/280 and 193/280 under asymmetric noise (+0.50 and +0.47), 47/56 and 42/56 on human labels (+0.96 and +0.71), and 17/70 and 26/70 on clean data (−0.28 and −0.13).

On the paired CPU subset, the reference includes only the exact matched radius. The 30 symmetric comparisons use 20% and 50% at 400, 800 and 1,400 labels on all five banks. Both rules win 21/30 with MLP against matched ProbCover alone (+0.59 and +0.74). Against the best of the three they win 18/30 (about +0.09) and 17/30 (+0.24), compared with 3/30 (−2.98) for disagreement. Both gain on 29/30 1NN points (+2.04 and +1.51). The two-observation limit has MLP gains +0.67 BYOL, −0.18 SimCLR, +0.70 Barlow, +1.19 MoCo and −1.19 ImageNet50. On human noise both average below the strongest MLP reference. These are small, inconsistent gains.

Reproduce with represented.py on the five banks, support_report.paired('represented', represented.METHODS), trial_cpu.py represented on those banks, then trial_cpu.py represented report.
