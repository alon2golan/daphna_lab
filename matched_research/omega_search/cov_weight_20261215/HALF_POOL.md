# Confirmation on disjoint acquisition pools

Lock the following protocol before generating results. The earlier clean 1NN gains were measured on the same feature bank and split throughout development. The reference family comparison is good for Poisson share and Positive square, but not their direct difference, and the ImageNet50 interval includes zero. Check sensitivity to changing the entire eligible population. Use the already-examined test set and the earlier training validation split as separate readouts. This cannot provide a new independent test set.

Randomly permute the original eligible training images with seed 20261216, split into two equal halves (one extra row on ImageNet50), then restore original eligible order within each. Use identical indices across CIFAR-100 encoders. Rebuild all balls, 13 nearest neighbors, spectral directions, three-ball shared kernel and full Gaussian kernel from scratch within each half. No image in the other half can be a candidate, a neighbor or a target. No annotations enter those calculations. Keep every observed label and the same 100-label batches. Use all 14 budgets from 100 to 1,400. Include the verified fixed human vector as well as clean for both CIFAR feature banks. Score every arm against clean labels. No new parameters fitted on the test data.

Freeze Shared votes with Poisson share as the candidate. Keep the existing three radii independent of seed and budget. Include the exact same kernel with Positive square, original immediate discount and unit weight for diagnosis. Compare against full-pool MaxHerding, full-pool U-Herding with the same acquired-only temperature calibration as the archive and unit bandwidth, and all seven ordinary ProbCover radii. Use the exact dense greedy routine for the common first 100 of both Gaussian controls. Check sparse continuation against the dense next 100 for every half. The original calibrated weight routine runs on CPU. The release with candidate subsampling and adaptive bandwidth is absent from this replication.

Report clean and fixed human separately. Compare to the strongest reference per budget with the previous fixed radius on that bank and separately with the best among all seven radii at each budget. Report gains over Positive square and unit as well, including losses. This is a test of transfer to different pool sizes, not an attempt to pick another method. Weight rules stay frozen even on a failure.

## Results

The pre-score manifest SHA-256 was 1a114b9870525a10573d40fa09639d780aa3bbaa856573ac2f62c2dbfef62965. Each CIFAR half contains 22,500 eligible images. ImageNet50 has 28,924 and 28,923. All six dense next-100 checks passed, all 130 U-Herding calibration prefixes matched their observed labels and the two halves in each bank have empty intersection. [Raw test and validation scores](half_pool_trials.csv) and [differences](half_pool_summary.csv) accompany the order archives.

| Clean 1NN | First half vs three, fixed | Second half vs three, fixed | First half, seven radii | Second half, seven radii |
|---|---|---|---|---|
| CIFAR-100 BYOL | 13/14 +0.99 | 12/14 +0.65 | 10/14 +0.36 | 11/14 +0.10 |
| CIFAR-100 SimCLR | 12/14 +0.67 | 10/14 +0.78 | 10/14 +0.28 | 7/14 +0.04 |
| ImageNet50 BYOL | 12/14 +1.21 | 7/14 +0.40 | 11/14 +0.73 | 5/14 +0.12 |

The complete selector won 66/84 clean test comparisons (+0.78 points) with fixed radii and 54/84 (+0.27) against the seven-radius comparison. On validation it won 62/84 (+0.48) and 46/84 (+0.06). Its incremental clean test gains vs unit-weight shared votes were 57/84 (+0.50), and vs Positive square 41/84 (+0.008). The close match to Positive square repeated. Transfer to both halves of ImageNet50 was uneven.

On the official human labels the candidate won 52/56 (+1.21) against the fixed benchmark, and 37/56 (+0.46) with all radii. The latter gain came from BYOL. On SimCLR both half-pool averages were negative. Reusing the test images, encoders and common annotation vectors makes these sensitivity checks correlated.

Open **coverherding ablation → Ball weights → Disjoint halves**. Use **Scorecard** to see both splits and compare directly to Positive square and unit weights.

## Reproduce

Use the same local inputs and single-thread environment as [the main screen](COVER_CHANCE.md). The full training labels and official clean CIFAR vector are checked before indexing. Rebuilding half pools creates temporary Gaussian files and sparse caches under the local scratch directory. Save the small locked order histories and results only.

    for b in byol simclr imagenet50
    do
        for h in 0 1
        do
            python half_pool.py "$b" "$h" both
        done
    done
    python half_pool.py lock
    python half_pool_score.py
    python ../../../vast_herding_dashboard_20261120/test_cover_chance_panel.py
