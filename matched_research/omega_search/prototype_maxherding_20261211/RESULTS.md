# Unchanged MaxHerding purchases, local class prototypes

The only intervention is the classifier used after each purchase. Keep the original raw MaxHerding order. Every head sees all purchased observations. The local and global prototype heads differ only in the covariance matrix. The official clean test set is scored at fourteen budgets, 100 through 1,400. No oracle rechecks.

## What changes in the classifier

1. Run the same published-style raw MaxHerding acquisition, with its archived Gaussian marginal gains. At budget \(B\), keep the bought IDs \(L_B\) and their ordinary noisy labels \(\tilde y_i\).
2. Once, normalize each eligible image feature, \(z_i=x_i/\|x_i\|\), and compute the eligible mean \(\mu\). For each image \(i\), find the 13 other eligible images with greatest cosine similarity. Define \(r_i=z_i-\tfrac{1}{13}\sum_{j\in N_i}z_j\). The global ablation sets \(r_i=z_i\).
3. Compute \(C=n^{-1}\sum_i(r_i-\bar r)(r_i-\bar r)^\top=V\operatorname{diag}(\lambda)V^\top\). Set \(A=V\operatorname{diag}(\max(\lambda_k,10^{-6}\bar\lambda)^{-1/4})V^\top\). High residual variance means that nearby training examples vary along that direction, so the map reduces its contribution to the similarity score.
4. Map each purchased or test image to \(h(x)=\operatorname{unit}[(z(x)-\mu)A]\). The frozen implementation multiplies by a common positive RMS gain before unit normalization. For each class actually observed, compute \(p_c=\operatorname{unit}(\sum_{i\in L_B:\tilde y_i=c}h(x_i))\). Predict the class maximizing \(h(x)^\top p_c\). No clean test labels enter any of these steps.

## Results against the strongest available reference at each budget

Entries show mean gain in accuracy percentage points and strict wins out of 14. The prespecified criterion requires at least +0.50 points and 12 wins. The fixed human annotation vector is a separate condition.

| Feature bank | Clean | Sym 20 | Sym 30 | Sym 40 | Sym 50 | CIFAR-100N |
|---|---:|---:|---:|---:|---:|---:|
| byol | +2.25 (14/14) | +2.00 (13/14) | +1.47 (12/14) | +2.11 (13/14) | +0.43 (9/14) | +1.98 (14/14) |
| simclr | +1.00 (14/14) | +1.38 (14/14) | +1.34 (14/14) | +1.46 (14/14) | -0.55 (4/14) | +1.01 (13/14) |
| imagenet50 | +0.12 (6/14) | +2.47 (14/14) | +3.03 (14/14) | +3.44 (14/14) | +3.36 (14/14) | — |
| tinyimagenet | +0.25 (12/14) | +0.11 (11/14) | +0.28 (11/14) | +0.08 (11/14) | +0.17 (10/14) | — |

Both CIFAR encoders pass on clean, symmetric 20–40% and the fixed human labels. Both miss at 50%. ImageNet50 passes under all four symmetric rates and misses on clean. Tiny ImageNet passes no condition. These are discovery results on one original annotation realization and one classifier seed. The 100–400 subset is less uniform. For example, CIFAR BYOL at 30% is −0.37 pp there and +1.47 over all fourteen budgets. ImageNet50 clean is +2.86 at 100–400 and +0.12 over the full curve.

Every comparison uses the same split, noise vector and budget. The three core banks have 714 native checkpoints across released U-Herding, TypiClust and calibrated ProbCover. The strongest pool also includes native MaxHerding, the full-pool U implementation, fixed ProbCover, original NPC and Weighted NPC, available raw-gallery 1NN scores, and same-Max-label SimpleShot, Wu weighted kNN, Hu PT+NCM and centered angular prototypes. The other acquisition methods retain their own purchased labels and original native classifiers. For the three additional same-label heads, all 1,134 rows match the exact purchase/observed-label hash, split, annotation and test count. The matched global head is the internal ablation, shown separately. Per-reference curves and the per-budget winner appear in `paired.csv`.

## Is the local covariance necessary?

Local minus global on identical purchased labels and otherwise identical formulas.

| Feature bank | Clean | Sym 20 | Sym 30 | Sym 40 | Sym 50 | CIFAR-100N |
|---|---:|---:|---:|---:|---:|---:|
| byol | +0.60 (11/14) | +1.22 (11/14) | +1.24 (14/14) | +1.83 (14/14) | +2.36 (14/14) | +1.32 (14/14) |
| simclr | -0.80 (2/14) | -0.28 (5/14) | -0.18 (4/14) | -0.16 (6/14) | +0.11 (9/14) | -0.18 (5/14) |
| imagenet50 | +1.19 (8/14) | +2.52 (14/14) | +3.28 (14/14) | +4.01 (14/14) | +5.03 (14/14) | — |
| tinyimagenet | -0.77 (2/14) | -0.61 (1/14) | -0.46 (4/14) | -0.50 (2/14) | -0.34 (3/14) | — |

Local covariance improves mean accuracy on ImageNet50 and CIFAR BYOL. On SimCLR, global covariance is stronger on clean, 20–40% symmetric and human labels. It also wins all five Tiny ImageNet settings. The supported claim on SimCLR covers the prototype classifier family; its local covariance component shows no consistent advantage.

On Tiny ImageNet the original screening pool of all five raw 1NN acquisition references plus same-label SimpleShot gives only +0.435 pp on clean (12/14) and +0.22 to +0.31 at the four noise rates (11/14 each). No scope advanced to the native MLP. The stronger headline also includes the three additional same-label heads. Official and held-out Tiny results are separated in the CSV.

Fresh synthetic draw results, equal-order checks, and the separate four-budget native comparison are in `confirmation/`. Fixed clean and human rows are measured once.

## Relationship to earlier metric learning

Relevant Component Analysis learns a distance by whitening pooled within-group covariance, using equivalence constraints. Daphna Weinshall coauthored that work. Neighborhood Preserving Embedding learns a projection from the reconstruction error of each image given its neighbors. Both establish prior art for reducing the influence of nuisance directions. [Bar-Hillel et al., JMLR 2005](https://www.jmlr.org/papers/volume6/bar-hillel05a/bar-hillel05a.pdf) · [He et al., ICCV 2005](https://doi.org/10.1109/ICCV.2005.167)

The recipe tested here estimates one residual per eligible image from its 13 unlabelled neighbors, applies a full-dimensional inverse fourth-root covariance map, and fits cosine means to the labels already bought. The experiment establishes the behavior of that combination. It does not establish priority for residual covariance, whitening, or prototype classification.
