# How far should a shared vote travel?

Freeze the comparison on all five banks. The original 13-peer choice came from the local classifier work. Here we change only the number of peers receiving vote credit per target, using 0, 3 and 39 alongside that 13. Keep the same 13-peer graph coordinates, the positive agreement factor, radius, eligible images, annotation draws and classifier. The zero case gives agreement inside the original ball without sharing. For 3 and 39 compare the existing directed and reciprocal designs. The 39 case tries to reduce the chances of splitting a large region in the first few batches. The 3 case checks if a compact grouping reduces cross-class mixing when the pool is already well covered.

Preserve the original 13 neighbors and use a cosine ranking over all training features to get the shorter and longer lists. At floating point cutoff ties prioritize membership of the original 13. Require exact reconstruction of both original orders. Use all banks with all 20 budgets, synthetic settings, and fixed human labels for CIFAR. The primary report uses 100 to 1,400, the best of the three main references and also the expanded set including the six new graph controls. No per-bank choice counts as a single method.

## Result

The zero, 3, 13 and 39 choices win 26, 34, 46 and 35 of 70 clean 1NN comparisons for directed votes against the [strengthened three](GRID.md). Gains are −0.37, −0.001, +0.34 and +0.001 pp. Mutual votes at 3, 13 and 39 win 32, 47 and 38 (+0.18 at 13). Retain 13 as the reference.
