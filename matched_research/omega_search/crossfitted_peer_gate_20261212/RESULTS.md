# Cross-fitted confidence gate

After ordinary MaxHerding selects the labeled images, two classifiers predict each test image: the frozen 50-neighbor diffusion head and the local covariance prototype. If their labels differ, the only new step chooses between them. No annotation is rechecked.

1. Hide one fifth of the observed training labels and fit both classifiers on the other four fifths. For every held-out image, compute each classifier’s margin between its two most likely classes. Convert each margin to its percentile among that classifier’s training-image margins.
2. Subtract the prototype percentile from the diffusion percentile to get $s(x)$. Repeat for five non-overlapping folds, so every labeled image has two genuinely held-out predictions.
3. Choose the single cutoff $t$ that gives the most agreement with the currently observed training labels. Refit both classifiers on all labeled images. For a test image, return diffusion’s class if $s(x)\ge t$, otherwise the prototype’s class. A cutoff smaller than every percentile difference chooses diffusion everywhere.

[Full frozen protocol and noise argument](PROTOCOL.md) · [Related published work](RELATED.md)

## Four registered budgets

Each entry gives strict wins/comparisons and mean paired accuracy gain at 100, 400, 800 and 1,400 labels. The symmetric or asymmetric column pools independent rate settings of 20, 30, 40 and 50 percent. Budgets use the same nested sequence of labeled images.

| Bank and setting | vs better of local prototype and diffusion | vs strongest registered reference | vs fixed zero threshold | vs fixed 50:50 blend |
|---|---:|---:|---:|---:|
| Independent CIFAR-100 SimCLR · clean | 3/4, +0.34 pp | 0/4, -0.61 pp | 1/4, -0.03 pp | 4/4, +0.44 pp |
| Independent CIFAR-100 SimCLR · symmetric | 12/16, +0.37 pp | 0/16, -0.90 pp | 5/16, -0.02 pp | 16/16, +0.56 pp |
| Independent CIFAR-100 SimCLR · asymmetric | 11/16, +0.28 pp | 2/16, -0.42 pp | 9/16, +0.03 pp | 15/16, +0.89 pp |
| Independent CIFAR-100 SimCLR · cifar100n | 4/4, +0.48 pp | 1/4, -0.18 pp | 2/4, -0.04 pp | 4/4, +0.77 pp |
| Original CIFAR-100 BYOL · clean | 3/4, +0.50 pp | 1/4, +0.02 pp | 1/4, +0.04 pp | 4/4, +0.69 pp |
| Original CIFAR-100 BYOL · symmetric | 14/16, +0.33 pp | 6/16, -0.37 pp | 10/16, +0.01 pp | 10/16, +0.36 pp |
| Original CIFAR-100 BYOL · asymmetric | 8/16, -0.02 pp | 2/16, -0.75 pp | 8/16, -0.12 pp | 10/16, +0.19 pp |
| Original CIFAR-100 BYOL · cifar100n | 3/4, +0.18 pp | 2/4, +0.08 pp | 2/4, +0.10 pp | 4/4, +0.47 pp |
| Original CIFAR-100 SimCLR · clean | 3/4, +0.34 pp | 0/4, -0.61 pp | 1/4, -0.03 pp | 4/4, +0.44 pp |
| Original CIFAR-100 SimCLR · symmetric | 9/16, +0.01 pp | 0/16, -1.06 pp | 8/16, -0.11 pp | 11/16, +0.17 pp |
| Original CIFAR-100 SimCLR · asymmetric | 14/16, +0.34 pp | 1/16, -1.00 pp | 8/16, -0.04 pp | 16/16, +0.71 pp |
| Original CIFAR-100 SimCLR · cifar100n | 4/4, +0.48 pp | 1/4, -0.31 pp | 2/4, -0.04 pp | 4/4, +0.76 pp |
| Original ImageNet50 · clean | 2/4, +0.39 pp | 2/4, -0.52 pp | 2/4, +0.01 pp | 3/4, +0.81 pp |
| Original ImageNet50 · symmetric | 15/16, +0.54 pp | 1/16, -0.54 pp | 4/16, -0.11 pp | 15/16, +0.77 pp |
| Original ImageNet50 · asymmetric | 7/16, -0.16 pp | 2/16, -0.72 pp | 6/16, -0.24 pp | 12/16, +0.81 pp |

The registered strongest reference includes both component heads, the direct global head, dynamic vs constant or zero-threshold controls, the 50:50 probability blend, prototype-prior variants, and the released Correct & Smooth implementation with local and global class probabilities. It also includes each bank’s available native classifier controls at the four shared checkpoints. CIFAR-100N is separate.

## Advancement and coverage

| Bank | Actual cells | Individual conditions passing the registered threshold |
|---|---:|---|
| Independent CIFAR-100 SimCLR | 140 | none so far |
| Original CIFAR-100 BYOL | 40 | none so far |
| Original CIFAR-100 SimCLR | 40 | none so far |
| Original ImageNet50 | 36 | none so far |

[All paired cells](paired.csv) · [All budgets and controls](summary.csv) · [Thresholds and out-of-fold counts](accuracy.csv). Conditional image-bootstrap intervals resample official test images within class. They do not measure variability across new acquisition or annotation seeds.
 [Paired test-image intervals](test_intervals.csv).
