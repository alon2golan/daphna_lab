# SimCLR curvature confirmation on a frozen 40k subpool

Freeze a single pool and a single fresh synthetic draw before seeing pilot outcomes. Use the archived 40,000 eligible image rows from pool seed 20261207. The original pool had 45,000 images. The same 5,000 validation images and 10,000 clean test images are used. This tests transfer to a changed pool and fresh annotations, with overlapping images and a shared representation.

Use symmetric label corruption at 20%, 30%, 40%, and 50% with draw seed 3, applied to the canonical 50,000 training labels using the released exact-flip generator. Reproduce the original four seed-zero arrays and verify the fresh exact full-vector flip counts. Verify the full feature-bank target vector against the official CIFAR-100N clean vector before applying the subpool indices. Report clean and fixed human fine labels as secondary, separate conditions.

Use the original linear radius plus center bootstrap rule, exponential and logarithmic curvature. Each uses the published strict 0.65 ProbCover first batch on the new pool and the same greedy score. The only change is the scalar transform: linear u, exponential 2^u−1 and logarithmic log2(1+u). The frozen exposed labels alone determine uncertainty. Report both nonlinear members individually and the lower of their accuracies at every cell. A clean 200-label gate must reproduce the archived original algorithm on the new pool with the linear transform. The four baseline methods are full-pool MaxHerding, classifier-margin U-Herding, released fixed-radius ProbCover and released ProbCover with a radius recalibrated using only the 40k training embeddings. Every method retains its own first batch.

Evaluate at 100, 400, 800 and 1,400 labels with the original seed-zero 300-epoch native classifier, and secondarily cosine 1NN. The primary comparisons use simultaneous MLP wins over the highest of the four references and a separate contrast against the linear control. Carry an individual or the pair forward for the symmetric family only if, at three of four rates, it wins at least three of four budgets and averages at least +0.50 points over the strongest reference. Require positive mean improvement over the linear control at those same rates to attribute the gain to curvature. Report all rates, both transforms, ties, and secondary settings regardless of outcome. One draw, overlapping budgets and a shared test set limit inference.

### Completed replication

The original linear selector reproduced its first 200 labels in order on the 40k subpool. ProbCover calibration on the 40k subpool again selected 0.50 (estimated purity 96.705%). All 168 native MLP and cosine 1NN checkpoints passed the membership and annotation checks. No nonlinear curve qualified at any of the four primary symmetric rates. The reference comparison and the direct linear comparison were both specified before the run.

| Symmetric noise | Linear vs strongest | Exponential vs strongest | Logarithmic vs strongest | All three vs strongest |
|---|---:|---:|---:|---:|
| 20% | 3/4, +0.035 pp | 2/4, +0.113 pp | 3/4, +0.140 pp | 2/4, +0.003 pp |
| 30% | 2/4, −0.403 pp | 2/4, −0.320 pp | 1/4, −0.585 pp | 1/4, −0.585 pp |
| 40% | 0/4, −0.630 pp | 0/4, −0.438 pp | 1/4, −0.503 pp | 0/4, −0.630 pp |
| 50% | 0/4, −0.475 pp | 2/4, −0.320 pp | 1/4, −0.443 pp | 0/4, −0.528 pp |

On clean labels, the exponential version won three of four budgets and averaged +0.298 pp. The all-three gain averaged +0.073 pp. At 20% symmetric noise, even omitting calibrated ProbCover leaves the identical four joint gaps (0.00, −0.07, +0.05, +0.03 pp). The checks establish that the original improvement is sensitive to the pool and annotation draw. The design changed both, so their separate contributions remain unknown. We closed this curvature family under its prespecified rule.
