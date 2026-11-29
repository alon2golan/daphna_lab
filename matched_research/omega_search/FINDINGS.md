# Acquisition findings

All accuracy changes are percentage points on the clean CIFAR-100 test set. The primary checkpoints are 400, 800, 1,200, 1,600 and 2,000 purchased labels. All herding and standalone uncertainty arms start with the same 100 purchases. The external ProbCover and NPC references choose their own first 100 using their released code. The standard acquisition pool contains 45,000 images.

## Risk-only MaxHerding

For each target j, sort the m already purchased examples by their similarity to it. Let y₁ be the closest observed class. Temporarily omit that neighbor and draw m of the remaining examples with replacement. Define u_j as the probability that the closest example in this resample has a different observed class. The code sums known rank probabilities exactly. For the next batch use omega_j = u_j in the original MaxHerding greedy equation. MaxHerding uses omega_j = 1. The matched additive control uses omega_j = 1 + u_j. The purchased labels and evaluation classifier are the same kinds in all three arms. Only the acquisition score changes.

Equivalently, resample all m purchased examples normally. A change of prediction requires that the closest example was omitted, which happens with probability (1−1/m)^m. The ordinary bootstrap probability of a change is therefore (1−1/m)^m × u_j. That factor is the same for every target in a batch and leaves risk-only greedy acquisition identical. In the three-neighbor example A, B, A the conditional instability is 7/8 and the ordinary instability is 7/27. This equivalence applies to the risk-only rule; the additive control uses the stated conditional scale. Resampling-based nearest-neighbor prediction has prior literature. The proposed component is using this instability as the full coverage weight. [Bagged nearest neighbors](https://academic.oup.com/jrsssb/article-abstract/67/3/363/7109474)

### Full-pool CIFAR-100N

| Purchased | MaxHerding 1NN | Additive control 1NN | Risk-only 1NN | vs Max | vs additive |
|---:|---:|---:|---:|---:|---:|
| 400 | 37.02 | 37.36 | 37.34 | +0.32 | −0.02 |
| 800 | 38.37 | 38.98 | 39.99 | +1.62 | +1.01 |
| 1,200 | 39.11 | 39.72 | 40.65 | +1.54 | +0.93 |
| 1,600 | 39.46 | 40.25 | 40.68 | +1.22 | +0.43 |
| 2,000 | 39.67 | 40.26 | 40.79 | +1.12 | +0.53 |

The mean gain is +1.164 versus MaxHerding, +0.576 versus the additive control, +1.374 versus the lab U-Herding and +1.250 versus base JS. Stratified paired bootstrap intervals over test images are [0.74, 1.59] and [0.23, 0.93] for the first two comparisons. Each bootstrap draw treats all five budgets for one test image together. The intervals condition on the selected sets and fixed human annotations. The human setting was one of eight screened domains.

The original 300-epoch neural classifier trained on exactly these purchases scored 38.53%, 44.66%, 47.34%, 48.52% and 50.34%. Risk-only's mean classifier difference was −0.194 versus MaxHerding (2/5 wins), −0.982 versus the lab's U-Herding (0/5), and −0.558 versus base JS (1/5). The human-label gain was specific to cosine 1NN.

Against the matched additive weight, the native classifier differences were +0.44, −0.95, −1.02, −1.78 and −1.12, or −0.886 on average. This reversed the positive 1NN difference on the same acquisition histories.

Two further 40,000-image acquisition pools gave +1.054 and +1.040 points versus MaxHerding, and +0.308 and +0.220 versus the additive control. They met the prespecified confirmation criterion in both pools. They share 35,576 training images (88.94%), the fixed human annotations and the clean test set. These are replications over pool composition.

At 2,000 labels, the two risk-only runs purchased 983 of the same images. On clean labels, the same two pools gave −0.176 and −0.402 versus MaxHerding.

Risk-only purchased more mislabeled images in the human condition (40.51% vs MaxHerding's 36.80%, averaged over budgets). A post-acquisition diagnostic holds each selected set fixed and evaluates the hypothetical clean label of its nearest anchor. Under this diagnostic the risk-only set scores 0.48 points lower. The measured penalty from using each anchor's actual human label shrinks by 1.64 points. Together these account for the observed +1.16. Clean training labels enter only this retrospective explanation. Training and reported accuracy use the original stored annotations.

### Risk-only replication on small pools

Across three 5,000-image subsets, risk-only gained +1.04 versus MaxHerding in symmetric noise, winning 44/45 budget–rate comparisons. Two unseen pools with independent symmetric 20/30/40/50% annotation draws gave +0.71 and 37/40 wins in total. The offset ablation averaged +0.35 on those new draws. Pool size matters because 2,000 labels cover 40% of a 5,000-image pool and 4.4% of the original pool. See `unit_risk/RESULTS.md`.

On the original 45,000-image pool, risk-only beat MaxHerding in 31/40 comparisons (mean +0.823), the additive control in 29/40 (+0.411), fixed-bandwidth lab U-Herding in 35/40 (+0.908), and base neighbor JS in 33/40 (+0.868). The budget means below use 1NN and the original annotations.

| Annotation condition | vs MaxHerding | vs additive |
|---|---:|---:|
| Clean | −0.124 | +0.022 |
| Human | +1.164 | +0.576 |
| Symmetric 20% | +1.106 | +0.800 |
| Symmetric 30% | +1.130 | +0.676 |
| Symmetric 50% | +1.448 | +0.722 |
| Asymmetric 20% | +1.182 | +0.554 |
| Asymmetric 30% | +0.732 | +0.138 |
| Asymmetric 50% | −0.054 | −0.198 |

### Independent symmetric noise on the original full pool

Both seeds use new annotations and the same 45,000 eligible feature vectors, initial 100 acquisitions, 10,000 test images and five primary budgets. Cells give the mean 1NN gain over the five budgets, in percentage points.

| Noise | vs Max, draw 1 | vs Max, draw 2 | vs additive, draw 1 | vs additive, draw 2 |
|---|---:|---:|---:|---:|
| Symmetric 30% | +2.660 | +2.368 | +1.896 | +1.336 |
| Symmetric 40% | +2.350 | +1.542 | +1.098 | +0.626 |
| Symmetric 50% | +1.670 | +1.798 | +0.982 | +1.092 |

Across 30 paired comparisons risk-only gained +2.065 over MaxHerding and +1.172 over the additive control, winning 28/30 against each. The two losses were at 400 labels on the second 30% and 40% draws. The conditions and budgets within an annotation seed share data and should not be counted as independent experiments.

On the original 50% symmetric draw, the native 300-epoch classifier scored 29.23%, 38.52%, 44.73%, 47.62% and 49.37%. Relative to MaxHerding it averaged −0.100 points (2/5 wins); versus fixed-bandwidth U-Herding −0.318 (2/5); versus base JS +0.232 (3/5).

### Published NPC on the identical human-label pool

Using cosine 1NN on all purchases, released NPC scored 42.49%, 43.98%, 44.63%, 44.40% and 43.92% over the five primary budgets. Risk-only herding trailed NPC in all five, by 3.994 points on average. Using only NPC's AUM-kept labels increased its 1NN accuracies to 45.40%, 48.49%, 51.61%, 50.49% and 50.80%. The herding improvement establishes a gain over its parent. The stronger NPC result motivated a matched transfer of the risk weight to NPC's original radius-ball coverage.

In that transfer, Netta's AUM filter and classifier run unchanged. Only the score for an uncovered target changes, from 1 to the bootstrap instability computed using the current AUM-kept anchors. On human labels the released 500-epoch classifier gained +0.41 points versus ordinary NPC (3/5) and lost 0.52 versus published Weighted NPC (2/5). All-label 1NN lost 0.62 against NPC (2/5). At 400 and 800 labels the classifier beat ordinary NPC by +2.40 and +2.69; at 1,200 the difference reversed to −2.26. Human labels did not establish a win over both published references.

On the original symmetric 50% draw the NPC transfer gained +0.62 on the released classifier, winning 2/5 budgets against ordinary NPC. The budget deltas were −0.07, +4.99, +0.79, −1.80 and −0.82. The highest gain was concentrated at 800 labels. All-label 1NN gained +0.45 (3/5 wins).

For the original risk-only herding method, the common all-label 1NN readout also trailed released NPC by 6.21 points and Weighted NPC by 4.80 on symmetric 50%. On human annotations its comparable mean differences versus Weighted NPC and ProbCover were −3.69 and −2.44.

The additive NPC control had the opposite pattern across the pilot conditions. For the released classifier on human labels it gained +1.03 against ordinary NPC, +0.10 against Weighted NPC, and +0.62 against the risk-only NPC variant. On symmetric 50% the risk-only variant gained +1.35 against the additive control (4/5 wins) and +2.13 against Weighted NPC (4/5). Neither weighting choice consistently beat both published NPC variants in these pilots. The fixed holdout tests use the original symmetric 30% and asymmetric 50% annotations.

## Broadcast disagreement

Native three-step broadcast JS bought the same set of images as MaxHerding at 400 and 1,200 labels in all seven archived clean and synthetic conditions. At 400 labels its median target weight was 1.000011–1.000019 across those conditions.

As a standalone score that buys the top 100 each round, broadcast JS averaged **−5.04** versus MaxHerding and **−3.47** versus random acquisition with 1NN evaluation (0/40 wins against either). Worst-of-two broadcast margin averaged +0.48 versus broadcast JS and −0.09 versus ordinary midpoint margin. On 32 single-batch comparisons from identical MaxHerding histories, broadcast JS averaged +0.01 against MLP-margin querying and −0.27 against continuing MaxHerding. Percentile rescaling and splitting the label pool between committee members are separate follow-ups.

Splitting the acquired labels between the two broadcast rules gained +1.60 over the original standalone JS, while remaining 3.44 points below MaxHerding. Percentile-rescaled JS inside MaxHerding gained +0.146 over all 40 primary comparisons. Symmetric 30% and 50% gained +0.36 and +0.61, and human and clean lost 0.16 and 0.20. Inside herding, worst broadcast margin averaged +0.005 against the mean-margin control, with 7 wins, 25 ties and 8 losses. Removing the unit offset from native broadcast JS while preserving the coverage objective is an additional one-component ablation.

With coverage retained, the original split-label JS screen gained +0.578 over MaxHerding (31/40) across the eight conditions. At symmetric 30% and 50% it gained +1.05 and +1.40; clean lost 0.10. Using raw JS as the entire coverage weight lost 3.444 against MaxHerding with 1/40 wins. Splitting the committee's annotation evidence was the most promising change within the JS family.

On six fresh full-pool symmetric draws, split-label JS gained +0.554 over the original broadcast weight and +0.552 over MaxHerding, with 23 wins and one tie in 30 primary comparisons against each. It trailed risk-only herding by 1.513 points (zero wins, one tie). The six means against the original JS ranged from −0.152 to +1.010. Over every nonshared budget from 200 to 2,000 the mean gain over the original was +0.542. This establishes a modest 1NN benefit for splitting the committee.

### Can the uncertainty score detect an already purchased wrong label?

On the same human annotations purchased by released NPC, held-out broadcast JS obtained mean AUROC 0.623 and average precision 0.476. The graph's mean observed-class margin obtained 0.826 and 0.690; its worst-of-two margin obtained 0.826 and 0.690. Released AUM led with 0.860 and 0.783. Each metric averages the five primary budgets. For the graph methods each image's annotation was withheld from propagation using five folds, then used to score its class margin. Clean labels were used to assess the four rankings. This diagnostic is separate from purchasing new images.

The same five-budget audit on symmetric 50% gave AUROC 0.604 for broadcast JS, 0.872 for the mean observed-class margin, 0.871 for the worst margin and 0.935 for released AUM. Their average precisions were 0.570, 0.798, 0.798 and 0.934, respectively.

## Normalization for a changed nearest label

Keep risk-only acquisition and divide each target's weight by the mean positive gain in similarity among candidates that would beat its current nearest purchased image. This gives each target an expected unit of normalized gain conditional on its nearest image changing. The normalization-only control uses the same denominator with a constant numerator.

The initial three 5,000-image pools gave +1.85 points over MaxHerding and +0.81 over risk-only under symmetric noise. On two fresh pools and noise draws, the candidate gained +1.16 over MaxHerding (29/40 comparisons), +0.21 over risk-only (22/40), and +1.44 over normalization alone (37/40). The additional gain over risk-only missed the prespecified 0.5-point threshold. At 400 labels it lost 0.78 to MaxHerding, and at 1,600 and 2,000 it gained 2.20 and 2.71. These last two budgets label 32–40% of this small pool. Full-pool acquisitions were submitted separately. See `takeover/REPLICATION_RESULTS.md`.

All eight 45,000-image settings finished. Relative to MaxHerding, the normalized method gained +0.557 points over 40 comparisons, with 31 wins. Relative to risk-only it lost 0.266 points, with 17 wins. Symmetric 50% was its strongest case, +1.948 over Max and +0.500 over risk-only. Clean and asymmetric 50% lost 0.950 and 1.220 to risk-only. The denominator did not deliver a robust incremental gain.

## Other acquisition weights screened

The first three 5,000-image pools covered eight conditions and five primary budgets each. Across those 120 comparisons, local correction gain averaged +0.420 against MaxHerding, nearest-anchor territory size +0.413, single-backup disagreement +0.304, additive bootstrap +0.293, all-anchor kernel variance +0.251, class-count utility −0.014 and nearest-anchor kernel variance −0.097. The separate acquired histories and scores can be inspected in the app under **5,000-image pilots**. These pooled means summarize exploratory screening.
