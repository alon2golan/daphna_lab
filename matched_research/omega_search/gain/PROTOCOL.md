# Correction gain

Freeze the development pool seed 20261129 and two replication pool seeds 20261130 and 20261201 before observing the new arm. Each samples 5,000 of the original 45,000 eligible images without replacement. The three pools may overlap. The label noise vectors, test set of 10,000 clean examples, and frozen BYOL embedding are shared with bootstrap herding. Human CIFAR-100N uses its pinned official fine-label vector after full-bank order verification.

For a target, order the m acquired annotations by similarity. Let y be the first annotation. Exclude that anchor and resample m times with replacement from the other m−1 anchors. The probability that the nearest surviving backup has rank r among those m−1, starting at 1, is

    p_r = ((m−r)/(m−1))^m − ((m−r−1)/(m−1))^m.
    q_c = sum of p_r over backups with annotation c.

Bootstrap gives the target weight 1+(1−q_y). Correction gain replaces the disagreement with the expected improvement under an explicit local model. Suppose a future target label and a replacement anchor label are independent draws from q. Retaining y is correct with probability q_y. Using the replacement label is correct with probability sum_c q_c². Weight the same herding gain with

    omega = 1 + sum_c q_c² − q_y.

Thus uncertain labels with no concentrated alternative receive less weight. This model approximates local label draws. Its expected gain is a model quantity and can differ from actual supervised accuracy gains, particularly under class-dependent label noise.

Use the native greedy coverage over the same 5,000 rows, with frozen weights within each 100-query batch, common first batch, 20 budgets and the clean official test labels. Compare correction gain, bootstrap, unit-weight MaxHerding, and the second-nearest-only control using cosine 1NN. Training observations alone enter the scores. Primary budgets are 400, 800, 1200, 1600 and 2000. Report the mean paired test accuracy difference in percentage points and the number of positive paired cells. Pool seeds vary only the candidate set. The same synthetic annotation pool is used for every method and every seed.

For example, suppose the nearest annotation is A. If backups give A and B equal probability, bootstrap assigns uncertainty 0.5, while replacing one fair draw by another gives a gain of zero. If backups give A probability 0.1 and B probability 0.9, bootstrap gives 0.9 and correction gain gives 0.1²+0.9²−0.1=0.72. The method invests in replacements backed by an alternative class. For any class distribution the weight is positive since sum q²−q_y ≥ q_y²−q_y ≥ −1/4. Neither the available clean labels nor any test label enters this score.

To reproduce, run pilot_gain.py BANK ARCHIVE HUMAN SEED OUTPUT once for each listed seed. The archive contains the hash-pinned native selector, original eligible split and fixed synthetic vectors. The feature bank contains ordered train/test features and labels; HUMAN contains the pinned CIFAR-100N arrays. score.py validates every result and the common first-batch order before reporting. The two nearest-neighbor draw model can be verified by enumerating all (m−1)^m draws at small m.

Expected reduction in downstream error is an established active-learning criterion. The candidate explored here is its particular local replacement model, combined with the native coverage objective. [Roy and McCallum, ICML 2001](https://groups.csail.mit.edu/rrg/papers/icml01.pdf)

Promotion criterion for this pilot is a mean advantage of at least 1 percentage point over MaxHerding and a positive mean paired difference against bootstrap on both replication seeds in the same prespecified domain (clean, symmetric, asymmetric, or fixed human noise), with gains at a majority of reported budgets. A successful pilot still needs the original 45,000-row pool and native classifier comparison.
