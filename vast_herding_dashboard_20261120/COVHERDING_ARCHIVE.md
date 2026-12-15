### How the five herding methods choose a batch of 100

1. Map each of the 45,000 eligible images to its unit-length BYOL vector $z_j$. Consider every unlabeled image as a candidate for labeling. The five herding methods start with the same 100 images, selected by steps 3–4 with unit weights.
2. For subsequent batches, let $L$ be all images that have already been labeled. Give each target image $j$ the weight in the table below. Freeze those weights for this batch.
3. Measure similarity by $K_{ij}=\exp(-\lVert z_i-z_j\rVert^2)$, with bandwidth 1. Set $c_j$ to the largest similarity between $j$ and any labeled image, or zero if there are none.
4. Score each available candidate $i$ by $G(i)=\sum_j\omega_j\max(0,K_{ij}-c_j)$. Pick the largest score, breaking ties by pool order. For every target update $c_j\leftarrow\max(c_j,K_{ij})$. Repeat until 100 distinct candidates are chosen.
5. Obtain one annotation per selected image and add them to $L$. Repeat at the next budget. Evaluate with an MLP trained on all labeled images and with cosine 1NN, which copies the closest observed label. Both use clean test labels.

### Quantities used in the table

- $N_j$ contains all pool images within distance **strictly less than 0.65** of $j$, including itself. $O_t=1$ if $t$ has no labeled image within that radius, otherwise zero. $H_j=\sum_{t\in N_j}O_t$ counts uncovered neighbors. If all coverage weights vanish, use unit weights.
- $p_1,p_2$ are the largest two class probabilities from the acquisition classifier, calibrated using a held-out portion of labels.
- $u_t$ measures how much the nearest-label prediction depends on one labeled image. Sort the $m$ labeled images by similarity to $t$. Set the closest aside and draw $m$ times with replacement from the other $m-1$. Then $u_t$ is the probability that the nearest drawn labeled image carries a different label from the original closest one. The code sums the draw probabilities exactly.

### What changes between methods

Each example computes one target's weight. If candidate $i$ improves that target’s similarity by 0.2, its contribution to the candidate score is 0.2 times the weight shown.

| Method | Target weight | Example | Motivation |
|---|---|---|---|
| MaxHerding | $1$ | A similarity gain of 0.2 contributes 0.2. | Give every image equal importance when improving its representation. |
| U-Herding (full pool) | $1-(p_1-p_2)$ | Probabilities 0.50 and 0.35 give weight 0.85. | Favor targets where the classifier has difficulty choosing between classes. |
| Uncovered-neighbor MaxHerding | $H_j$ | Of five neighbors, two still lack a labeled image nearby. Weight = 2. | Favor targets that could represent several still-uncovered images. |
| Uncertainty-weighted neighbors | $H_j + \sum_{t\in N_j} O_t u_t$ | Two uncovered neighbors with uncertainties 0.1 and 0.8 give $2+0.1+0.8=2.9$. | Give extra influence to the individual uncovered neighbors with fragile predictions. |
| Uncertainty-weighted center | $H_j + H_j u_j$ | Two uncovered neighbors and center uncertainty 0.3 give $2+2(0.3)=2.6$. | Prioritize a target when it represents uncovered images and its own prediction is fragile. |

### Why CovHerding and ProbCover can pick different images

ProbCover starts with zero labels and selects its own first 100. At every step, ProbCover picks the candidate whose radius ball contains the most currently uncovered images. After each pick it marks that ball covered. CovHerding uses the same kind of count as a **target weight** at the start of the batch. Each pick then maximizes weighted **Gaussian similarity improvement** across the pool.

For example, consider a target 0.70 away from a candidate. ProbCover gives the candidate zero credit for that target because 0.70 exceeds 0.65. In CovHerding their similarity is $e^{-0.70^2}\approx0.613$. If the target’s current best similarity is 0.50 and its uncovered-neighbor count is 3, it contributes $3(0.613-0.50)\approx0.34$ to the candidate’s score.

### Netta’s NPC baselines

**NPC** selects images by radius coverage. After each batch, AUM scores how consistently a classifier favors each observed label during training. Images kept by the filter count as coverage centers in the next batch.

**Weighted NPC** also uses the suspected noisy centers and the estimated clean fraction to downweight coverage in their neighborhoods. This gives those areas partial coverage credit.

Both curves use the published acquisition histories. For comparison with herding, the MLP and cosine 1NN use all labeled images at each budget.

### Split coverage variants

Each batch starts with a target weight for each image. To compute the plain weight for target \(j\), sum these contributions over pool images \(t\):

| Family | Contribution of image \(t\) to target \(j\) | How the next image is chosen |
|---|---|---|
| Gaussian | Positive improvement in Gaussian similarity from adding \(j\) over the best selected center for \(t\) | Weighted MaxHerding |
| Radius | One if \(t\) is within the radius of \(j\) and still uncovered, zero otherwise | Weighted ProbCover |
| Original hybrid | Same uncovered radius count | Weighted MaxHerding |
| Kernel-weighted radius | Gaussian similarity between \(j\) and \(t\) within the radius, zero outside. Already covered neighbors still contribute. | Weighted MaxHerding |

**Neighbors** multiply each contribution by \(1+u_t\) before summing. **Center** multiplies the completed sum by \(1+u_j\). **Plain** uses the sum directly. We recompute target weights once per batch. The selector updates coverage as it chooses each image.

**5-NN uncertainty** uses the five nearest labeled images. If the most frequent class appears three times, uncertainty is \(1-3/5=0.4\). The matched bootstrap variant uses the resampling probability described above. Comparing the two at the same placement isolates the uncertainty change.

### New MaxHerding weights

Both methods start from zero labels and select their own first 100 images. With $N$ eligible training images, compute $K_{ij}=\exp(-\lVert z_i-z_j\rVert^2)$ from unit-length features. Initially set the best similarity $c_j=0$ for each target. Published MaxHerding assigns $\omega_j=1$. **Only $\omega_j$ changes** below.

1. **Local ball.** At the start of a batch ending at budget $B$, let $k=\min(N-1,\lceil N/B\rceil)$. Let $T_j$ be target $j$’s similarity to its $k$th nearest *other* training image. Set $\omega_j=\mathbf1[c_j<T_j]/\max(1-T_j,\epsilon)$, where $\epsilon$ is machine precision. Use unit weights if every weight is zero. Freeze until the next batch. For $T_j=0.80$ and $c_j=0.70$, the weight is 5. If $c_j=0.82$, it is zero.
2. **Density vote.** Compute one fixed weight vector before selecting any images. Target $t$ considers itself and the images within distance 0.65. Define $d_t$ as their count. If the greatest neighbor count strictly exceeds $d_t$, send $t$’s one vote to the neighbor with that greatest count. Choose the closest among ties, then the lowest eligible row index. Otherwise $t$ votes for itself. Set $\omega_j$ equal to the votes received by $j$. Every target votes once, so $\sum_j\omega_j=N$.
3. **Shared selection and evaluation.** With either weight vector, choose the available image $i$ maximizing $\sum_j\omega_j\max(0,K_{ij}-c_j)$, breaking score ties by eligible row order. Update $c_j\leftarrow\max(c_j,K_{ij})$ after each choice. Obtain the labels of the 100 selected images. At each budget through 1,400 report the same MLP and cosine 1NN trained on all labeled images on clean test labels.

**ImageNet50 last-batch trial.** Start from U-Herding's labeled images through budget minus 100. For each target, take the observed class $y_a$ of its closest labeled image and its calibrated class probabilities $p$. Add $p_{\max}-p(y_a)$ to its usual U-Herding weight $1-(p_{\max}-p_{\mathrm{second}})$. Freeze that weight for the same Gaussian greedy selection of the final 100 images. Repeat from the original U-Herding history at every tested budget.

**ImageNet50 neighborhood JS, full acquisition.** Use U-Herding’s first 100 labels. After each batch, train and temperature-calibrate the same classifier on all currently labeled images. For each target $j$, collect its class-probability vector and those of its five closest other eligible images. Write $\bar p$ for their mean. Replace U-Herding’s margin weight with $\omega_j=\tfrac16\sum_{k=1}^6\mathrm{KL}(p_k\|\bar p)$. Identical predictions give weight zero. Freeze the weights, run the usual Gaussian greedy selection for 100 images, obtain their ordinary labels, and repeat.

**Two MaxHerding trials from zero labeled images.** Both use ordinary labels, the original feature bank for training, and the same native MLP and cosine 1NN. Each changes one step in selection.

1. **Consensus targets.** For each unit feature $z_j$, average its 13 nearest other training features to obtain $m_j$. Set $t_j=(z_j+m_j)/\|z_j+m_j\|$. Use $K_{ij}=\exp(-\|z_i-t_j\|^2)$ in ordinary MaxHerding. Candidates keep their original direction $z_i$. Start with $c_j=0$, choose the image maximizing $\sum_j[K_{ij}-c_j]_+$, and update $c_j\leftarrow\max(c_j,K_{ij})$ after each pick. Here $[x]_+=\max(x,0)$.
2. **Two representatives.** Use the original Gaussian similarities between raw features. For each target keep its two highest similarities to distinct labeled images, $b_1\ge b_2$, initially zero. Replace the original best similarity $b_1$ in the coverage objective with $(2b_1+b_2)/3$. Select the image maximizing $\sum_j([K_{ij}-b_1(j)]_+ + [K_{ij}-b_2(j)]_+)$. Insert its similarity into each target’s top two and repeat.

**Nearest-rival MaxHerding.** Cluster the unlabeled training features with the same k-means used for radius calibration. Initialize each target’s covered similarity to its greatest similarity to an image in a different cluster, $c_j=\max_{g(i)\ne g(j)}K_{ij}$. Then use ordinary MaxHerding’s score and updates. If the nearest rival scores 0.80, a candidate scoring 0.86 earns 0.06 for this target. The motivation is to reward a representative once it outranks the nearest rival.

**Local-covariance acquisition.** From the eligible training pool, subtract each image’s 13-neighbor feature mean. Take the covariance $C$ of those residuals. Set $v_i=\mathrm{unit}((z_i-\bar z)C^{-1/4})$. Use $v_i,v_j$ in place of $z_i,z_j$ in the Gaussian kernel. Keep unit target weights, start from zero labels, and train and test the original classifier on the original features. The matched global control computes $C$ directly from the training features.

**Expected change in a class mean.** Use the original calibrated U-Herding classifier to obtain $p_j(c)$ for each eligible image. Let $n_c$ be the number of observed labels in class $c$ and $m_c$ their mean unit feature; use the zero vector when $n_c=0$. If image $j$ receives label $c$, its class mean moves by $(z_j-m_c)/(n_c+1)$. Replace the original margin weight with $\omega_j=\sum_c p_j(c)\|z_j-m_c\|^2/(n_c+1)^2$. The count-only ablation drops the squared-distance factor. Use ordinary U-Herding’s Gaussian marginal, feedback, and classifiers in all subsequent steps.

### Prototype boundary distance as a target weight

Use the original MaxHerding kernel and the original first 100 labels. At each later round, give each observed class a unit prototype in the 13-neighbor residual-covariance feature space. For each target $v_j$, let $a$ be its nearest prototype by cosine. Its distance to the nearest decision boundary is $d_j=\min_{c\ne a}v_j^\top(p_a-p_c)/\|p_a-p_c\|$. The numerator is the lead of class $a$ over rival $c$. Dividing by the length of the separating normal gives the smallest movement that would make those classes tie. The target weight is the fraction of eligible images with a greater distance, counting a tied distance as half a vote. For example, a target closer to its boundary than 90% of the pool has weight about 0.90. Fit the prototypes using only labels available before the batch. Select 100 images using the unchanged greedy sum of weighted kernel improvements. Compare the original 300-epoch MLP on both arms and separately compare the identical local prototype classifier on both arms.

### New ProbCover uncertainty weights

**Matched target change in ProbCover and MaxHerding.**

1. Use only eligible training features. For each target image $j$, average the raw unit features of its 13 nearest *other* images to get $m_j$. Set $t_j=(z_j+m_j)/\|z_j+m_j\|$. The direct controls use $t_j=z_j$; the candidate image always keeps its original $z_i$.
2. **Radius ProbCover.** From zero labels, an unused candidate $i$ earns one point for each as-yet-uncovered $j$ with $\|z_i-t_j\|<\delta$. Include $i$’s own index in its ball. Choose the highest score and mark its targets covered. Use the same radius calibrated on raw features in both arms: 0.50 for CIFAR-100 BYOL and SimCLR, 0.65 for ImageNet50 BYOL.
3. **Gaussian MaxHerding.** From zero labels, use $K_{ij}=\exp(-\|z_i-t_j\|^2)$. Choose the image maximizing $\sum_j[K_{ij}-c_j]_+$, then update $c_j\gets\max(c_j,K_{ij})$; initially $c_j=0$. Both methods repeat the selection, obtain ordinary annotations in batches of 100 and evaluate on original unsmoothed features.

**Which part of target smoothing helps?** Count the candidates that cover target $j$, including itself. Call this count $q_j$. The first control takes $q_j$ from the smoothed graph and connects the target to itself and its $q_j-1$ nearest other images in the original features. This isolates which images cover it. The second test starts with $q_j$ from original radius-0.65 ProbCover and chooses the $q_j-1$ other images nearest the smoothed target. For example, a target originally covered by four images still has four possible representatives. Both tests use the original ProbCover selection rule.

**NPC with two AUM masks.** The released NPC implementation already fits AUM twice. Each fit marks some observed labels as reliable. Let $I$ and $E$ be the reliable labeled sets from the first and second fits. The original acquisition uses $E$.

1. For each target $j$, set $O_j(M)=1$ if none of the centers in $M$ covers it in the original ProbCover radius graph. Otherwise set it to zero. Before the first batch both sets are empty.
2. **Only the score changes.** Original NPC credits target $j$ with $O_j(E)$. The candidate credits it with $[O_j(E)+O_j(I)]/2$. A target covered under just one fit earns half a point. This averages two assessments of whether a nearby label can represent the target.
3. Sum the credits in each available candidate’s ball. Pick the largest sum with the released tie rule. Clear the credits it covers. Repeat until 100 images are selected, receive their ordinary labels, then run the two original AUM fits again. The second fit defines the training labels for the same released 500-epoch classifier.

**Uncertainty multiplier trial.**

1. Begin with the **released ProbCover first 100**. For target $j$, let $N_j$ contain itself and all neighbors at distance below 0.65. With $L$ the set of images labeled before this batch, compute $H_j=\sum_{t\in N_j}\mathbf1[N_t\cap L=\varnothing]$. This counts still-uncovered targets near $j$.
2. Rank the $m$ labeled images by similarity to $j$. Set the nearest one aside. Draw $m$ times with replacement from the other $m-1$. Let $u_j$ be the exact probability that the nearest drawn label disagrees with the original nearest label. The matched linear center-bootstrap rule assigns $\omega_j=H_j(1+u_j)$.
3. **Change only the uncertainty multiplier.** The exponential rule sets $\omega_j=H_j\,2^{u_j}$. The logarithmic rule sets $\omega_j=H_j[1+\log_2(1+u_j)]$. At $H_j=2$ and $u_j=0.5$, the linear, exponential and logarithmic weights are 3, 2.83 and 3.17. All three multipliers equal 1 at $u=0$ and 2 at $u=1$.
4. Freeze the weights for the batch, using unit weights if all vanish. For each available image $i$, sum $\omega_j$ for every still-uncovered $j\in N_i$. Select the highest score using the released tie rule and mark the selected ball covered immediately. After 100 choices, obtain their labels, recompute $H,u$ and repeat. Use the same MLP and cosine 1NN trained on all labeled images for evaluation. Direct comparisons to the linear rule start at 200 labels.

### Calibrated, balanced coverage

1. **Build the neighborhoods.** Normalize the training features. With k-means, group similar images into 100 clusters for CIFAR-100 or 50 for ImageNet50. For each feature bank choose the largest tested radius $r$ for which at least 95% of images have only members of their own cluster in their ball. Let $B(i)$ contain every training image at distance strictly below $r$ from $i$. The clusters and the radius use training features alone.
2. **Start from zero labels.** Each target image $j$ belongs to cluster $g(j)$. Let $C_g$ count the distinct images in cluster $g$ already covered by a selected ball. Initially $C_g=0$. The two candidate methods give target $j$ the same weight, $\omega_j=1/(1+C_{g(j)})$.
3. **Choose how to measure similarity.** Balanced radius uses $K_{ij}=1$ if $j\in B(i)$ and $0$ otherwise. Balanced Gaussian uses $K_{ij}=\exp(-\lVert z_i-z_j\rVert^2)$ on the normalized features $z_i,z_j$. This choice of $K$ is the only difference between the two family members.
4. **Pick one image and update.** For each target keep $q_j$, its best similarity to a previously selected image, initially zero. Choose the unused $i$ maximizing $\sum_j \omega_j\max(0,K_{ij}-q_j)$. Set $q_j\leftarrow\max(q_j,K_{ij})$. Mark every newly covered target in $B(i)$ once, increment its cluster count, and update the weights immediately. Both members use the same radius balls to update counts, including the Gaussian member.
5. **Label and evaluate.** Obtain one ordinary label per selected image in batches of 100. Train the same native MLP on all labeled images at 100, 400, 800 and 1,400 labels. The direct controls use unit weights throughout. They are calibrated ProbCover for balanced radius and MaxHerding for balanced Gaussian. The scorecard also includes fixed-radius (0.65) ProbCover and classifier U-Herding.

**Worked radius example.** Image A would newly cover eight images in a cluster where 19 images are already covered. B would cover three in a cluster where one is covered. Calibrated ProbCover picks A because $8>3$. Balanced radius picks B because A scores $8/(1+19)=0.4$ and B scores $3/(1+1)=1.5$. Balanced Gaussian uses the same weights and gives each target credit for its actual increase in similarity.
