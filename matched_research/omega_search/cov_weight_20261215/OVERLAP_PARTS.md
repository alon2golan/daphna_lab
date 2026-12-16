# Which part of the overlap should count?

The last study found that suppressing represented directions helped both main CIFAR encoders but hurt clean 1NN in ImageNet50 relative to the unweighted shared kernel. For cosine graph directions let p = max(0,z_s dot z_j)^2. The Positive square rule adds p to the discount count at j for each selected s. Use the exact identity p = p² + p(1−p) to isolate why this might hurt.

1. Primary, overlap variance. Add p(1−p) only. If two images are almost certainly interchangeable, their already small marginal gain may be sufficient. Discourage another ambiguous representative when many earlier ones are only partial matches. This is the variance of a Bernoulli variable with mean p. No probability calibration is assumed.
2. Control, squared support. Add p² only. This counts close matches most strongly, as if two independent checks have to agree on the match.

Both change only the summand in 1/(1+sum). Start from zero on the exact same three-radius shared kernel as Positive square, updating after each choice. No class labels enter selection. Lock all ten orders on the three primary banks and the two transfer encoders before validation. Use the original unit, Positive square and Poisson share comparators. Primary endpoint is clean 1NN with 100–1,400 labels. Show every 100 through 2,000 in all conditions, including the fixed checked human vector on every CIFAR feature bank and the clean original test labels. Check both candidates on the earlier training validation split. Run the primary rule under the same CPU MLP even for a negative result. Do not select a different rule per encoder. Test half pools if the same rule gains against Positive square on all three primary validation banks and passes the main clean criteria.

## Results

Order manifest SHA-256 8edfbac865e0ca44e6deb9a9fb092d077eca0c6da877a93fc3bfe17396fe103b. On the three primary banks, neither variant improves on Positive square consistently. No half-pool promotion. Use [Ball weights → Shared votes → Overlap components](http://127.0.0.1:18510/coverherding-ablation) for the comparisons.

| Clean 1NN vs best of three | Overlap variance | Squared support | Positive square |
|---|---|---|---|
| CIFAR-100 BYOL | 5/14 −0.37 | 6/14 +0.03 | 13/14 +0.58 |
| CIFAR-100 SimCLR | 3/14 −0.01 | 11/14 +0.45 | 13/14 +0.63 |
| ImageNet50 BYOL | 2/14 −0.48 | 13/14 +0.72 | 13/14 +0.62 |
| CIFAR-100 Barlow Twins | 7/14 −0.08 | 7/14 +0.05 | 10/14 +0.35 |
| CIFAR-100 MoCo | 5/14 −0.23 | 7/14 +0.16 | 11/14 +0.34 |

The primary variance rule won only 5/42 (−1.96 points) under the MLP on the main clean banks. On symmetric noise the 1NN results were 45/168 (−0.71) for variance and 54/168 (−0.44) for squared support. On asymmetric noise they were 65/168 (−0.65) and 63/168 (−0.29). On fixed human labels on BYOL and SimCLR they were 4/28 (−0.40) and 13/28 (+0.18). Both parts are useful together. This study offers no reason to switch to either alone.

Reproduce using [the same pinned environment](COVER_CHANCE.md).

    export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    for b in byol simclr imagenet50 barlow moco
    do
        python overlap_parts.py "$b"
    done
    python overlap_parts.py lock
    python overlap_parts.py valid
    python overlap_parts.py test
    for b in byol simclr imagenet50
    do
        python overlap_parts.py "$b" 0
        python overlap_parts.py "$b" 1
    done
    python overlap_parts.py mlp
    python test_overlap_parts.py
    python ../../../vast_herding_dashboard_20261120/test_cover_chance_panel.py
