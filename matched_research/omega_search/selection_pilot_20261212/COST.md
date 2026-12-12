# Cost of the local and global prototype transforms

Measured once on the local Apple CPU using NumPy with VECLIB_MAXIMUM_THREADS, OPENBLAS_NUM_THREADS and OMP_NUM_THREADS each set to 2. Timers cover the original training geometry up to and including constructing the inverse fourth-root matrix. They exclude disk I/O, initial unit normalization for covariance, application of that matrix to train and test features, acquisition and prediction. These are hardware-specific elapsed times. Raw training features were already available.

| Bank | Eligible rows | Dimensions | One float64 covariance | Global covariance alone | Local covariance alone | Exact 13-neighbor search | Global fit | Local fit with neighbors cached | Local fit from scratch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CIFAR-100 SimCLR | 45,000 | 512 | 2 MiB | 0.060 s | 0.059 s | 19.26 s | 0.08 s | 0.26 s | 19.53 s |
| CIFAR-100 BYOL | 45,000 | 512 | 2 MiB | 0.057 s | 0.058 s | 20.03 s | 0.07 s | 0.27 s | 20.29 s |
| ImageNet50 BYOL | 57,847 | 2,048 | 32 MiB | 1.07 s | 1.19 s | 60.35 s | 1.91 s | 3.08 s | 63.42 s |

For a unit training vector z, the global method uses the row r = z. The local method uses r = z minus the mean of the 13 nearest other training vectors. Stack these rows, subtract their column means and form one matrix C = RᵀR/N for each method. C has d rows and d columns. Neither method fits one covariance per image. Computing C costs O(Nd²), diagonalization O(d³), and saving C costs O(d²). The matrix sizes above exclude the training bank, temporary arrays and eigensolver workspace. This implementation holds residuals for N images, using O(Nd) extra space.

The exact local neighbor search takes O(N²d) time in 96-image blocks and retains only 13 neighbors per row. Its index order hashes agreed with all three [original prototype audits](../prototype_maxherding_20261211/maxhead.py). Fixed training features and the same eligible split allow reuse across all budgets, noise types, draws and selection orders. The covariance estimator touches no labels or test features. A changed backbone or eligible pool requires recomputation.

[Timing code](geometry_cost.py) · [Original implementation](../../local_evidence/geometry.py) · [SimCLR](simclr_geometry_time.csv) · [BYOL](byol_geometry_time.csv) · [ImageNet50](imagenet50_geometry_time.csv)
