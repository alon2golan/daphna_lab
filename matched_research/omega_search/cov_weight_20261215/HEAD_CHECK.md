# Why do the classifiers disagree?

Take the 210 existing MLP fits for five selectors. Replay the exact images, observed labels and class assignments, and verify all membership hashes and 1NN scores. This analysis uses hidden training truth and test outcomes **after selection only**. The 15 checkpoints per synthetic rate cover 400, 800 and 1,400 images on five banks. The human vector applies to 12 CIFAR points.

| Condition | Conflict nearby, PC → disagreement | Nearest annotation wrong, PC → disagreement | Change vs. PC, 1NN | Change vs. PC, MLP |
|---|---:|---:|---:|---:|
| Symmetric 20% | 33.49 → 66.40% | 18.10 → 13.62% | +2.50 | −2.70 |
| Symmetric 50% | 49.99 → 79.90% | 48.99 → 40.81% | +5.44 | −2.25 |
| CIFAR-100N | 29.80 → 65.01% | 32.95 → 29.87% | +1.79 | −1.52 |

Conflict means the percentage of labeled images with another labeled image in their ball bearing a different annotation. Exposure means the share of test images served by a nearest labeled example whose observed training annotation is wrong. These are distinct from classification errors. At 20% noise, the percentage of test images lying inside any selected ball dropped 3.71 pp and the true class match of the nearest example fell 2.14 pp. The selected set also lost effective class diversity, measured as the reciprocal of the sum of squared true class frequencies. Repeated visits can shield a nearest-neighbor decision from a bad label while providing a trained classifier with many conflicting examples. These observations are associations.

On the 120 correlated changes vs. ProbCover for the four alternatives under synthetic noise, the correlation with MLP was about +0.80 for a cosine class-prototype head and −0.13 for 1NN. The prototype head is a screening diagnostic. Every neural score in this study comes from the fitted 300-epoch MLP.

Reproduce with head_diagnosis.py byol simclr moco barlow imagenet50 report using the existing feature caches and noise_mlp.csv.
