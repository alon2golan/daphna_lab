# Which disagreements deserve a label?

Frozen after the tuned-radius study and before these trajectories. The previous shared prototype score on the published U-Herding selector lost on ImageNet50. The fraction of joint improvements with another target declined from 0.136 to 0.019. On the tuned ProbCover graph prototype regret by itself improved the two new ImageNet50 seeds by 1.05 points. In the released selector, adjusted Gini beat the released margin on 10/14 budgets by roughly 0.28 points on seed zero. This motivates switching between prototype regret and model uncertainty using the votes themselves.

## Common inputs

1. Start from the exact 100 of the respective parent. Keep all ordinary labels. ProbCover uses the strongest plain radius selected by the original clean test MLP, 0.65 on CIFAR and 0.85 on ImageNet50. This choice is exploratory. MaxHerding uses the full-pool Gaussian at h = 1. Released U-Herding uses the authors' sampled pool and adaptive bandwidth. Keep both U-Herding implementations in the comparisons.
2. Before each later batch train and calibrate the stock acquisition MLP on this arm's labeled set. Let p be the class probabilities for target j. Compute the existing partially whitened training prototype of each observed class. Assign each of the 13 closest other training images by raw feature cosine to its closest prototype. The histogram of these predictions divided by 13 is q. Use all eligible training images for this fixed neighbor map in each version, including when the released objective samples targets. Only past annotations enter p and the prototypes.
3. Write A and B for the two most likely classes under p, r for the mean of the remaining class probabilities and d=(p_A−p_B)/(p_A+p_B−2r), zero at an exact tie. Use the established adjustment implementation including its degenerate whole-vector fallback. Let g=1−d², m=max(q) and R=m−p·q. Compare these choices of the target weight.

| Rule | Weight | Interpretation |
|---|---|---|
| Parent | 1 or 1−p_A+p_B for released U | Standard acquisition |
| Prototype regret | R | Excess probability of disagreement over always choosing the prototype vote winner |
| Total disagreement | R + (1−m) | Cost of disagreeing with one random prototype vote |
| Adjusted Gini | g | Normalized disagreement of two independent draws from the adjusted pair |
| Conditional regret | R + (1−m)g | Keep the excess cost. Count the unavoidable disagreement only to the extent the model is uncertain |
| Pair disagreement | [1−d(q_A−q_B)]/2 | Probability that a model draw and a prototype vote disagree on the leading pair |

Conditional regret lies in [0,1] because R≤m. It interpolates between R and total disagreement with mixing fraction g. For unanimous votes it equals 1−p of the unanimous class. This is an acquisition heuristic. The stated disagreement is exact for the hypothetical draws. It need not equal test error. For the pair rule, project a vote outside A and B onto each of the two classes with equal probability. This gives A probability (1+q_A−q_B)/2. Independently draw A with probability (1+d)/2 from the adjusted classifier pair. Expanding the probability these draws differ gives the expression in the table. Average over tied runners-up. If the classifier leaders tie the result is 1/2.

4. Freeze the weights for the next 100 selections. Greedily maximize the original sum over j of ω_j max(0, K_ij − C_j) and update coverage immediately. Get one label per selected image after completing each batch. Keep the native evaluation MLP trained for 300 epochs on all those labels, plus raw cosine 1NN as a separate diagnostic. No rechecks or alternate evaluation classifier.
5. The 42 trajectories cover each new weight on all three parents under clean labels on both CIFAR-100 encoders and ImageNet50 BYOL. Include the fixed human CIFAR-100N vector for both CIFAR banks after verifying all 50,000 original labels before indexing. Preserve clean test labels. Fill the missing same-graph controls. Reuse controls only with matched split, seeds, annotation hashes and identical initial membership. Verify the substitution on an identity case and check the changed selections.

## Independent repeats of the published selector

Use fresh seeds 1 and 2 for the published selector's actual candidate permutations, its 300-epoch acquisition classifier and the 300-epoch evaluation classifier. Keep the same bank, eligible order, annotation vectors and classifier split as the fixed full-pool controls at those seeds. The seed-zero data adapter identifies the same features. Its selector samples candidates from a separately seeded NumPy stream. Check every proposed candidate permutation against an independent stream, require a changed cold start relative to zero and identical initial orders within each seed. Never reuse the old calibration checkpoint. Log and verify all 13 new classifier seeds, temperatures, bandwidths, candidate sets and membership hashes. At the first changed batch compare the same calibrated probe, original margin and candidates in both arms. No warm-start advantage can be credited to the replacement.

Run released U-Herding for all three clean banks and the two paired human conditions. On ImageNet50 repeat the previous adjusted Gini weight as well. These two new seeds are also the external released reference for the previous tuned-radius repeats. Each new comparison against a stronger panel uses the per-seed maximum before taking averages. The new candidate permutations vary the released starting batch as intended. The full-pool arms keep their respective deterministic starting batches.

## Decision rule

Score every 100 through 1,400 with 1NN and the 100, 400, 800 and 1,400 checkpoints with the original MLP. Compare against the parent, the pointwise best of MaxHerding, full-pool U-Herding and optimized ProbCover, then add released U-Herding and the full archive. Complete the 14 MLP points for any clean weight winning at least three of the four over its parent or over the three main methods with mean gain of at least 0.50 pp and positive gain over its parent. Keep paired human curves when expanding CIFAR-100. Record whether either new weight beats the components alone. A candidate needs 12/14 and at least 0.50 points on each bank for the stronger claim, including replication on new selection seeds. Screen results alone cannot establish that. No radius, budget, or seed is selected to favor the candidate. Related work includes [Uncertainty Herding](https://arxiv.org/abs/2412.20644), [Query by Committee](https://doi.org/10.1145/130385.130417), [ProbCover](https://arxiv.org/abs/2205.11320) and the [earlier prototype regret](../prototype_regret_20261212/PROTOCOL.md).

## How much should a third rival count?

After the four initial ImageNet50 checks, total disagreement and prototype regret lost on the released selector. Pair disagreement improved on plain released U-Herding by only 0.09 points. Test three single-posterior replacements on clean ImageNet50 first under all three acquisition kernels. Keep the same four-budget rule for extension.

Use the average probability r outside the two leaders as above. Set x_c=max(0,p_c−r) and v_c=x_c/Σx. Take v uniform for an exactly uniform posterior. Mixing any nonuniform p with a uniform background by a fraction less than one scales all x by the same positive factor. The normalized v is unchanged in exact arithmetic. This does not imply that noisy training has this effect on p.

* **Multiclass excess Gini** uses 1−Σv², the probability two independent draws from v disagree.
* **Leader versus rest** uses 2 max(v)(1−max(v)), the probability exactly one draw gives the leading class. This differs by the probability two different non-leading classes are drawn.
* **Ordinary Gini** uses 1−Σp² as the control for subtracting the background. The impurity itself has precedent, including [DeepGini](https://arxiv.org/abs/1903.00661).

When only two classes remain, both excess scores equal half the previous adjusted Gini, which keeps the same ranking if this holds at every target. With p=(0.50,0.25,0.25,0), v=(0.6,0.2,0.2,0). The scores are 0.56 and 0.48. The two-draw difference of 0.08 counts disagreements between the two alternatives. Use the classifier and its weights only. No prototype predictions enter these arms.

## How many other centers could improve a target?

Freeze an additional clean ImageNet50 screen before collecting its orders. The strongest CIFAR result already repeats on both encoders. ImageNet50 needs to improve over both forms of U-Herding. Keep the original three kernels and their original cold starts. Use the previous adjusted uncertainty u=1−d, calculating it in the parent candidate order. At the start of the next batch let N be the number of its available candidates and k the number of these with K_ij>C_j for a particular target j. One testable reason to query an uncertain target is that few other candidates could still improve its coverage. The competing idea is that the target represents a region worth labeling only when many candidates could improve it.

Draw a hypothetical batch of b=100 distinct centers uniformly. Its probability of missing all k improving centers is M(k)=choose(N−k,b)/choose(N,b). It is zero if N−k<b. No sampling is needed. Set M(0)=1 and use M(k+1)=M(k) max(0,N−b−k)/(N−k). Compare u·M(k) and u·(1−M(k)) to u. This is exact for the event of a strict improvement under a random batch. A larger Gaussian gain can still matter even after such an improvement. These probabilities do not describe how the actual greedy batch is distributed. The weights remain fixed while greedy coverage is updated after each pick.

With N=5, b=2, k=2 there are 10 distinct pairs and only 3 avoid both centers. For u=0.8 the two weights are 0.24 and 0.56. Zero possible gains imply zero contribution under every rule. For ProbCover use the tuned radius 0.85. Reuse the two exact Gaussian adjusted-margin controls and add the missing adjusted margin on the 0.85 graph. Run the same four-point screening rule and verify every qualifying trajectory at all 14 budgets. Extend to CIFAR with its official paired human condition if either new weight clears the strongest four on at least three of the four points with mean ≥0.5 pp, then require full-curve confirmation. Keep the stronger comparison against the adjusted-margin ablation visible.

## Multiclass repeats

The leader-versus-rest score cleared the four-point gate against the main three on the released selector. On all 14 pilot budgets it won against those three with a mean 1.00 point gain. The advantage against the strongest of four was 0.41 at 9/14, short of the desired criterion. Check whether its direction survives the same two independently generated candidate streams as the other repeats. Run the two-class adjusted margin at the same two seeds as a controlled ablation. Compare against the actual released parent and previous adjusted Gini as well. Do not change the lead threshold, pool, noise or seed selection.

## Which alternatives matter?

Use the same leader-versus-rest rule on CIFAR-100 BYOL and SimCLR with all three parents. Carry CIFAR-100N in parallel in every case. The official training clean-label vector is verified at full length before the eligible indices are applied. All comparisons use the original clean test labels. For ImageNet50 isolate the two operations using one substitution at a time on all three parents. Use the original screening and promotion rule.

* Without background correction, replace v by p. The two independent draws now disagree on the leading class with probability 2 p_A (1−p_A).
* Keep the correction but count a disagreement only between A and B. The probability is 2 v_A v_B. It drops 2 v_A (1−v_A−v_B), the mass of leader-versus-rest events involving lower-ranked classes. Under ties, every valid choice of two leaders has the same product.

For p=(0.5,0.25,0.25,0), v=(0.6,0.2,0.2,0). The original corrected leader-versus-rest score is 0.48. The uncorrected score is 0.50 and the two-leader-only score is 0.24. This is a test of the acquisition rule. The underlying binary Gini formula is standard.

## Does the calibration split hide hard examples?

The ImageNet50 released leader-versus-rest pilot did not survive its independent candidate streams. The standard acquisition MLP fits on four fifths of the labeled images. Its other fifth calibrates temperature. Hold out a second, disjoint fifth using the next block of the same permutation and fit exactly the same MLP with the same seed, training epochs and temperature rule. Use no extra labels. The ordinary first fit, selector, evaluation and training-label vector stay fixed within each parent. The extra acquisition fit costs more computation. Publish both controls below, including the simple averaged classifier, for each of the original three kernels. Compare directly with ordinary U-Herding in both settings. General use of classifier committees in active learning is established, for example [Beluch et al., CVPR 2018](https://openaccess.thecvf.com/content_cvpr_2018/papers/Beluch_The_Power_of_CVPR_2018_paper.pdf).

Let p and q be the predicted distributions of the two fits. Apply the same multiclass excess correction separately to get z and t. Let A be the largest entry of (z+t)/2. Write a=z_A, b=t_A, m=(a+b)/2. Average the scores across tied A.

* Mean margin uses the original classifier U-Herding weight on (p+q)/2. This control changes only the source of the probabilities.
* Mean leader uses 2m(1−m), the two-draw leader-versus-rest weight on the averaged adjusted predictions.
* Separate draws use a(1−b)+b(1−a). They disagree on the leading class if one votes for it and the other does not. This equals 2m(1−m)+(a−b)²/2. Thus a=0.9, b=0.1 gives 0.82 while a=b=0.5 gives 0.50 even though both means are 0.5. If the fits agree exactly the extra term vanishes and the one-fit leader score is recovered.

Begin with ImageNet50 clean and the same three kernels. Re-use the original screen rule. Require the separate draws to improve on both two-fit controls as well as the published references for a claim about the disagreement term. Require fresh seeds before drawing conclusions. The evaluator uses a single original 300-epoch fit as in every other experiment.

## Does the same acquisition weight improve both parent methods?

Complete the ten unscored MLP budgets on each of the ten existing fresh Shared Prototype Regret MaxHerding orders. Keep the four existing readouts at 100, 300, 700 and 1,100. The orders and readouts are reused only after checking annotation and selected-set hashes, with prediction-level equality to plain MaxHerding at 100. Use the previously held-out seeds for both clean CIFAR encoders, ImageNet50 and fixed human annotations on both CIFAR encoders. The parallel ProbCover study uses the existing matched optimized-radius arms. Compare each to its own direct parent and also show the strongest four. The three setups and both parents are all mandatory for the clean transfer claim. Differences on nested budgets are descriptive.

## Is the apparent disagreement just vote sampling?

Freeze this last exploratory screen while the separate seed 3 confirmation runs. Its results cannot change which weight gets confirmed. Preserve the existing unshared Prototype Regret geometry, 13 neighbors, model and original selectors. Change the scoring rule, then reduce the bias from a small number of votes. Use all three kernels on clean ImageNet50. Use tuned ProbCover and MaxHerding on both clean CIFAR-100 encoders with their paired human-label conditions. Follow the same four-point extension rule and report the comparator with and without the correction. The two Gaussian versions and ProbCover have their own matched controls.

* **Brier regret.** For a local prototype vote distribution q, use half the squared Euclidean distance between p and q. This is the difference in expected half-Brier loss of predictions p and q when the label is drawn from q. It is zero when the classifier and peer distribution agree exactly.
* **Distinct-neighbor correction.** Subtract (1−Σq²)/(2(k−1)), where k=13, and clip at zero. Before clipping this equals the average over ordered distinct neighbors r and s of (p−e_r)·(p−e_s)/2, where e is the one-hot class prediction. Under independent votes from a fixed distribution and fixed p the expectation is its true half-squared distance to p. Actual neighbor predictions are correlated, and clipping introduces bias. The rule is an acquisition heuristic.

For p=(0.3,0.7) and votes (10,3), ordinary prototype regret is approximately 0.377, the Brier regret is approximately 0.220 and the corrected score approximately 0.205. Proper scoring rules in active learning have precedent, including [Tan, Du and Buntine, NeurIPS 2021](https://proceedings.neurips.cc/paper/2021/hash/5a7b238ba0f6502e5d6be14424b20ded-Abstract.html). The specific use of local prototype vote residuals inside these marginal coverage sums is the component under study.
