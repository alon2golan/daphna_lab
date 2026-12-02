# Which uncertainty should weight MaxHerding?

The existing additive rule improved on MaxHerding with the neural classifier, but was slightly behind lab U-Herding. We test two explanations. A single nearest backup can disagree because that one purchase is mislabeled. Alternatively, a disagreement between nearest labels can be irrelevant to the neural classifier that ultimately predicts test classes.

## Selection

Start with no labels and buy 100 images per batch. For each pool target j, compute its weight using only the images bought in earlier batches and their observed annotations. With no purchases all weights are one. Freeze the weights during the batch. With current centers C (previous purchases plus this batch's selections), define coverage c(j) as the largest Gaussian similarity from j to C, or zero initially. Pick the available i maximizing the sum over j of omega(j) times max(0, K(j,i) - c(j)). Update c and repeat until the batch has 100 images. Obtain their stored annotations, retain all 100, then evaluate native 300-epoch MLP and cosine 1NN on all purchases. Continue through 2,000. For fixed nonnegative weights the objective is monotone submodular: a target's incremental gain can only decrease as its current coverage increases. The claim is per batch, conditional on its weights.

MaxHerding uses unit weights. U-Herding uses classifier uncertainty v = 1 - (largest calibrated probability - second largest). This study uses the lab's fixed-bandwidth implementation. Base neighbor JS and the previous 1+u method are additional paired controls. The respective weighting and coverage objectives follow the published [MaxHerding](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/11051_ECCV_2024_paper.php) and [U-Herding](https://proceedings.iclr.cc/paper_files/paper/2025/hash/0302fb83c62991efbccf0a003e4f5a92-Abstract-Conference.html) framework. [Hall and Samworth](https://academic.oup.com/jrsssb/article-abstract/67/3/363/7109474) studied bagged nearest-neighbor classifiers. [Seung, Opper and Sompolinsky](https://collaborate.princeton.edu/en/publications/query-by-committee/) studied disagreement-based querying. Our proposed changes concern which local events count toward a target's coverage weight.

## Two independent backups

Rank all bought labels by decreasing similarity to target j, keeping acquisition order for ties. Write y for the nearest observed label. Put ranks 2,4,6,... in group A and 3,5,7,... in B. From each group of n anchors, draw n times with replacement, independently across groups. Its representative is the nearest anchor drawn. The class distribution q_G(c) is exact: sum over within-group ranks r with label c the mass ((n-r+1)/n)^n - ((n-r)/n)^n. The groups are disjoint; independence is conditional on the observed anchors and features.

| Experiment | Weight |
|---|---|
| Both backups disagree with y | 1 + (1-q_A(y))(1-q_B(y)) |
| Both agree on the same alternative | 1 + sum over c different from y of q_A(c)q_B(c) |

The difference in bonuses is exactly the probability that both backups oppose y but choose different alternatives. No noise rate, clean training label or new threshold enters either score.

## Classifier margin times backup disagreement

With the old u = probability that the nearest backup has a different label from y after excluding the closest and drawing m times from the remaining m-1 purchased anchors, use omega = v(1+u). Here v is the native calibrated top-two uncertainty on the same acquisition history. The existing 1, 1+u, and v complete the factorial ablation. Each cell runs its own greedy acquisitions after its shared start. Subtracting the effect of v versus 1 from the effect of v(1+u) versus 1+u measures the interaction on test accuracy. The product is a heuristic; v and u are not assumed statistically independent.

## Evaluation and interpretation

Full grid: the archived BYOL 45k/5k/10k split, original annotation draws, seed zero, budgets 100–2,000 in steps of 100. Comparison window: every budget from 400–2,000. Report human CIFAR-100N separately; the study validates the full clean label alignment before indexing the fixed human annotation vector. Synthetic noise: symmetric and asymmetric 20/30/40/50%. The same clean test labels and native evaluation procedure apply to all methods. No AUM, rechecking or label correction. For every arm, report both readouts, strict paired wins, ties, losses, and per-condition gains. The primary readout for choosing an improved method is neural test accuracy.

Before inspecting new accuracies, define an improvement worth confirming as at least +0.5 percentage points mean and a strict majority of paired wins over *each* of MaxHerding, the previous additive weight and lab U-Herding, across the grid or within a named domain (clean, human, all symmetric or all asymmetric). Base JS is reported alongside these comparisons. Single-rate differences remain exploratory. The margin-product arm tests one change against U-Herding directly. The two-backup arms additionally run on two fresh 5,000-image pools and new synthetic draws with 1NN. Nested budgets are not independent trials. A full-grid or domain win on the native head calls for fresh-draw or fresh-pool confirmation with the same head before a general performance claim.
