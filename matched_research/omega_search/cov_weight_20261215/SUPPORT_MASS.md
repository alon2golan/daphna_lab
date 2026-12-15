# Does overconcentration explain the loss on an MLP?

Retrospective checks on the 210 matched fits in head_check.csv show that a nearest-label takeover often creates a very similar pair of training images with conflicting labels. The empirical number of effective true classes, 1/sum_c p_c², also drops. Check whether reducing the vote for already well-represented directions preserves the nearest-neighbor gain without as much loss for trained models.

Use only 13-neighbor graph coordinates z, computed from eligible training features as in SPECTRAL.md. Unit-normalize them. For a target j, set m_j = sum over labeled i of (z_i dot z_j)². In a graph of disjoint regular components with one component per class, the embedding is a rotation of class indicators, so this would count labeled examples of the target's class. Dividing by 1+m gives the posterior variance of the mean for that ideal class under a unit normal prior and unit noise variance. In the real graph it is just a soft count. This differs from weighting by the number of images covered or solving a full covariance system.

Freeze omega at the beginning of each 100-label batch. Use D_j, the number of disagreement votes, and O_j, the 0/1 indicator of an uncovered target. First compare D_j/(1+m_j) with D_j on the same closer graph. Second, take a coverage-first score [13 O_j+(1-O_j)D_j]/(1+m_j) and compare against its unweighted version. Third, change only the ProbCover target weight from 1 to 1/(1+m_j), keeping the original eligibility. Round scaled weights to 5 decimals. Preserve the first 100 labels and all other steps, including the clean-sweep radius per bank. Include every synthetic rate, clean and aligned human CIFAR-100N on every CIFAR bank.

To detect a loss of coverage, include one simple control with no spectral graph change. Prioritize total new coverage and use disagreement to resolve ties, via omega_j = (13N+1) O_j + D_j on the closer graph. Since at most 13N disagreement votes exist, one new target outweighs every possible disagreement gain. This differs from selecting a new label to correct a previously labeled image. No image is ever labeled twice.

Primary reports cover 100–1,400 in hundreds against the fixed references. First use all-label 1NN and a fast cosine prototype diagnostic. On the earlier 210 fits, paired changes in prototype accuracy are more correlated with the paired change in MLP accuracy than changes in nearest-neighbor accuracy. This is a screening measure and is never reported as neural accuracy. Verify promising changes with the same CPU MLP. The existing U and NPC controls apply only to 1NN. Any new class-balance measurements are retrospective.

## CPU confirmation

After the initial screening, take three fixed representatives. The support-discounted disagreement has the highest mean improvement against the main three on asymmetric and human labels among these choices. Coverage first limits the estimated prototype loss while retaining most of the 1NN wins. Absolute priority gives the largest symmetric prototype increase but appears to lose on 1NN. Evaluate these three at all 42 existing paired classifier checks. Verify the order and annotation hashes, then compare with the 210 completed pilot fits. Never choose a different rule for each bank when reporting a single result.

## Results

Strict wins and average gain over the maximum of MaxHerding, full-pool U-Herding and ProbCover at both fixed radii per checkpoint. Cosine 1NN, 100–1,400 labels, one draw, fixed clean test sweep. Results are exploratory.

| Weight | Symmetric | Asymmetric | Human | Clean |
|---|---:|---:|---:|---:|
| Disagreement | 239/280 +3.55 | 195/280 +1.20 | 48/56 +1.42 | 4/70 −1.72 |
| Discounted disagreement | 243/280 +3.47 | 198/280 +1.53 | 49/56 +2.05 | 5/70 −1.12 |
| Coverage first | 237/280 +2.26 | 186/280 +0.87 | 48/56 +1.56 | 19/70 −0.24 |
| Discounted coverage first | 233/280 +2.13 | 179/280 +0.81 | 49/56 +1.59 | 29/70 −0.12 |
| Discounted ProbCover | 83/280 −0.86 | 69/280 −0.59 | 21/56 −0.24 | 27/70 −0.18 |
| Disagreement as tiebreaker | 116/280 −0.51 | 93/280 −0.42 | 35/56 +0.11 | 20/70 −0.15 |

The strongest noisy weight by win count wins only 98/280 against AUM-filtered NPC on symmetric noise (−0.69 pp). Its gains vs. the best of the three are +1.90, +2.36 and +5.83 pp for BYOL, SimCLR and ImageNet50 respectively. Against NPC the same three are −7.53, −6.55 and +15.64. Mean gains pooled across banks mask these differences.

The 126 matched MLP checks show the effect is classifier-dependent. Compared with the best of three at the exact same PC radius, discounted disagreement wins all 30 symmetric 1NN comparisons (+4.12 pp) but only 8/30 with the MLP (−1.16). Coverage first wins 28/30 and 11/30 respectively (+2.83 and −0.33). The strict tiebreaker wins 19/30 and 9/30 (+0.13 and −0.58). All three lose on average with the MLP on human annotations. See the [retrospective diagnostic](HEAD_CHECK.md) and [follow-up](REPRESENTED.md).

Run support_mass.py on byol simclr moco barlow imagenet50, then support_report.py, then trial_cpu.py support_mass on the same banks, then trial_cpu.py support_mass report. Each CPU fit is joined on bank, condition, seed, budget, selector, labeled membership and annotation hash. The support-discounted rule only uses the training graph.
