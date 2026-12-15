# Additional graph control

The results below use the earlier radius grid. Use the [updated comparison](GRID.md) for the stronger ProbCover control.

Compare against [Bhusal et al., Fermat ProbCover, Algorithm 1](https://arxiv.org/abs/2611.13448). This is an independent implementation on our embeddings and split. The paper uses other datasets. We use the previously fixed Euclidean radius on each of the five feature banks and exponents 2, 3 and 5. We do not claim these are the authors' tuned values. The direct graph is the matched ProbCover graph. Use the sum of Euclidean edge lengths raised to p, with a cutoff equal to radius raised to p. Dijkstra is truncated at that cutoff. Algorithm 1 excludes self edges. Check a second version that includes self like our lab's native ProbCover. Use eligible unselected centers and stable pool-order ties.

Keep the same budgets, clean test images, cosine 1NN and original annotation vectors, including aligned human labels on all CIFAR feature banks. One geometric selection shared across settings. Compare the strongest of the six runs at each budget as an extra stress test, separately from the original references. The direct graph is fixed before evaluation. Recheck against all-pairs shortest paths on small graphs.

## Sharing votes on a path ball

In the first fixed-radius measurements the p=3 graph improved plain ProbCover on CIFAR BYOL and on MoCo. Can grouping votes keep those gains? Change only the ball in the existing shared and graph-agreement rules. Replace the Euclidean ball with the path ball for p=3 on all five banks, with p=2 as a weaker geometry control. Use the same 13 nearest peers and the same graph coordinates as before. Keep self as in our native graph. Replay the full direct-radius selectors and the two path controls before scoring. Reuse all original conditions. Test the 14 low budgets against the best of all original references and six new Fermat controls. This choice follows the first observation and remains exploratory.

## First 100 labels only

After looking at the direct and path-ball results we found a distinct early advantage on multiple CIFAR encoders for reachability with p=5. Freeze a single change across all banks. Take the first batch from the p=5 Fermat graph (self included to match our native convention), then resume the original Euclidean shared votes with graph agreement, initializing the credited amounts with the actual first 100 centers. Repeat p=3 as a control. Also run each without spectral agreement and with ordinary Euclidean ProbCover instead of sharing. The latter isolates the value of grouping given identical first batches. Use all conditions and all budgets on all five banks. No dataset-specific choice of exponent or switch time. Evaluate gains over the original clean best of three and over all controls.

## Results

Against the strongest combination of all prior references and six new graph controls per budget, graph agreement wins 42/70 at +0.11 pp and the reciprocal version wins 38/70 at −0.05. Graph agreement wins all 14 on ImageNet50 at +1.43 pp. Replacing the direct ball everywhere with the p=2 path version raises that to +1.49 but lowers the win count on SimCLR from 12 to 10. Using p=5 only for the first batch on the original graph-agreement method improves its gain against the original three on SimCLR (+0.59 to +0.84) and lowers it on ImageNet50 (+1.72 to +1.09). The strongest graph at every budget is a retrospective comparison. It is not one deployable policy.

Compile fermat_paths.cpp as a C++17 shared library in the same cache as nearest_gain.so. Run test_fermat.py to check all-pairs and greedy parity. For each bank run fermat.py, path_votes.py, first_path.py and links.py. Run fermat_report.py once. The full [per-budget scores](fermat_grid.csv) and [paired aggregates](fermat_summary.csv) keep these methods separate from the main CovHerding page.
