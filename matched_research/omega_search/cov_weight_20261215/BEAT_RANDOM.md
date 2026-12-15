# Would random selection have found a closer representative?

Hold the full-pool MaxHerding kernel, the first 100 selections, label batches, partial gains and classifier fixed. Let b_j be the maximum current kernel similarity to target j, and k_j the number of eligible pool images with strictly higher similarity than b_j. Recompute k_j each batch. The chance that a hypothetical set of m independent uniform draws with replacement from the N images improves the best similarity is

    p_j = 1 − (1 − k_j/N)^m.

Use this probability directly as the primary target weight. The rank depends on the actual selected set, unlike a static radius or degree. Measure the opposite weight 1−p_j and the combination p_j/(1−b_j) to separate the effect of relative gain. Keep further updates of b_j within each 100-image batch, holding only the weights fixed. Use all eligible training images, even when far outside ProbCover balls. There are no labels in the selection rule. For a binary ProbCover kernel on uncovered points, k_j is exactly the degree, which would repeat the previous hit test. Thus rerun only the Gaussian parent and keep the unchanged, tuned ProbCover comparison.

Run the usual 29 condition pairs on CIFAR-100 BYOL, SimCLR and ImageNet50 BYOL, including verified CIFAR-100N. Primary clean endpoint is 100–1,400 over the three fixed reference families. The parent must reproduce all 2,000 archived images. Screen the learned classifier only on a clear clean win.

## Result

On the three clean banks the win-probability weight won 3/42 (−0.63 pp) vs. MaxHerding. Its complement won 28/42 (+0.41) and the relative version 9/42 (−0.40). Against the best of the three reference families the same rules won 0/42 (−3.18), 4/42 (−2.14) and 0/42 (−2.94). Even the strongest of the three variants by symmetric noise average lost to the best reference by 2.34 pp. No MLP follow-up. Reproduce with beat_random.py byol simclr imagenet50 report using the pinned complete-kernel continuation cache.
