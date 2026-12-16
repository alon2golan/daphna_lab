# Does the support normalization work on other pools?

Effective dimension met the clean full-pool counts against the three families, with an incremental gain over Immediate discount only on ImageNet50 among the primary three. Check all halves despite those small negative direct changes on CIFAR. These halves have been used in previous experiments and share the original test set. They check sensitivity to the pool and do not constitute a blind replication.

Use the frozen [half-pool protocol](HALF_POOL.md) with the original controls. Evaluate Equal source, Effective dimension and the midpoint between unit source factors and Equal source, f=(1+1/e_s)/2. The midpoint is an ablation of the graph-specific coefficient. Recreate the graph within each half and require an exact match to all 1,400 Immediate discount choices in each. Verify the same clean and fixed CIFAR-100N annotations, memberships and clean test labels. Freeze all histories before scoring. Report both the previous fixed PC radius and the strongest among the seven fixed radii per budget. All halves use full-pool U-Herding.

## Results

On clean data, Effective dimension won 68/84 (+0.778 points) against the strongest of the three families with fixed ProbCover. The corresponding figure was 52/84 (+0.269) after allowing the best of seven radii at every budget. The mean remained positive on all six halves, ranging from +0.022 to +0.814 under that stronger control. It won 62/84 (+0.493) against shared unit weights, 48/84 (+0.034) against Immediate discount and 42/84 (+0.010) against the midpoint. It scored 40/84 (−0.004) against Poisson share. The data give little reason to prefer the adaptive correction to a fixed 50% correction on these pools. Test and training-validation results, including paired CIFAR-100N, are in mass_half_summary.csv.

For each of byol, simclr and imagenet50 run `python mass_half.py BANK HALF` at HALF 0 and 1. Then run `python mass_half.py lock` and `python mass_half.py test`. Use the [same setup](MASS_SHRINK.md) throughout.
