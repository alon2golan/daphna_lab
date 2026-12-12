# Shared-coverage ProbCover selects different images

Each bank used the original eligible images and reference radius 0.65. The 1,400-step unit replay matched all ordered choices on each of the three original banks. After a shared 100-image start, both selectors greedily cover previously uncovered targets. The new rule weights a target by the probability that a center newly covering it can also newly cover a uniformly chosen one of its 13 closest training neighbors. The control instead draws that center uniformly from all remaining candidates. The same native 300-epoch MLP is trained on every observed label. No label filtering, class prototypes or additional annotations are involved.

## First differing choice

The following choices were recomputed from the original graph and the identical common prefix. Each score was checked against every available candidate. IDs refer to the original training rows, starting at zero. Ties follow the released selector.

| Feature bank | Choice | Plain ProbCover image | New targets | Weighted score | Shared-coverage image | New targets | Weighted score |
|---|---:|---:|---:|---:|---:|---:|---:|
| CIFAR-100 SimCLR | 101 | 1568 | 28 | 13.73 | 30993 | 23 | 21.78 |
| CIFAR-100 BYOL | 102 | 2216 | 50 | 33.75 | 19356 | 50 | 41.02 |
| ImageNet50 BYOL | 101 | 18470 | 21 | 5.19 | 34262 | 20 | 11.63 |

On clean SimCLR, the two 400-image sets have 246 images in common. Shared coverage achieves 45.00% accuracy, plain ProbCover 43.56%. These are different sets even after ignoring all differences in order.

## Clean official test images, 100 to 1,400 labels

Strict wins include every budget in the denominator, including the forced tie to ProbCover at 100. Gains are in percentage points. The best reference can change at each checkpoint. The eight-control comparison includes original NPC and Weighted NPC with their released classifiers. All three core references use the same MLP.

| Bank | Different images at 1,400 | vs ProbCover | vs best three | vs best eight | vs independent center |
|---|---:|---:|---:|---:|---:|
| CIFAR-100 SimCLR | 581 | 12/14, +0.79 | 12/14, +0.71 | 11/14, +0.60 | 13/14, +0.67 |
| CIFAR-100 BYOL | 553 | 9/14, +0.20 | 9/14, +0.20 | 9/14, +0.20 | 9/14, +0.20 |
| ImageNet50 BYOL | 466 | 13/14, +1.88 | 0/14, −8.26 | 0/14, −8.87 | 13/14, +1.23 |

The SimCLR mean gain over the best three has a class-stratified paired 95% test-image interval of [+0.41, +1.02] pp. Each resample keeps the same test image together across methods and budgets. The 10,000 resamples condition on the selected histories, one seed and the observed baseline winners. They do not account for screening multiple methods or for variability across training seeds. Direct baseline intervals remain blank for BYOL and ImageNet50 when any required exact prediction file is missing.

At symmetric noise 20–50%, the four-budget native screen against the best three yielded 6/16 (−0.14 pp) on SimCLR, 5/16 (−0.08) on BYOL and 0/16 (−6.17) on ImageNet50. Asymmetric 20–50% gave 5/16 (−0.22), 5/16 (+0.03) and 0/16 (−6.73). The separate official fixed human-noise condition gave 5/14 (−0.38) on SimCLR and 4/14 (−0.40) on BYOL. The screen includes all 332 scheduled original-MLP scores and 812 raw 1NN scores for both selection rules. Only clean SimCLR passed the three-baseline gate.

[Acquisition formula](../PROTOCOL.md) · [Transfer protocol](PROTOCOL.md) · [Paired measurements](paired.csv) · [First choice](first_choice.py) · [SimCLR intervals](simclr/clean_intervals.csv)
