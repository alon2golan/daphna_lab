### Same labels, different classifiers

**1. Freeze the labeled set.** For each budget from 100 to 10,000, reuse the exact MaxHerding or ProbCover prefix, or the first images in a uniform shuffle. Keep every labeled image and its observed label. Test images never influence fitting. The original shortlist used 100–1,400 labels. The Budget winners view compares three ranges.

**2. Choose the vectors used for covariance.** Normalize frozen embeddings with $u(x)=x/\|x\|_2$ and write $z_i=u(x_i)$. The original Local classifier uses the 13 nearest other training images by cosine similarity. Global uses the same pool.

$$d_i^{L}=z_i-\frac1k\sum_{j\in N_k(i)}z_j, \qquad d_i^{G}=z_i.$$

$$\bar d=\frac1N\sum_i d_i,\quad D=\frac1N\sum_i(d_i-\bar d)(d_i-\bar d)^\top.$$

**Within-class covariance** changes the vectors used to estimate $D$. For each labeled image $i$, subtract the mean of images carrying the same observed label $y_i$. For a class with only one example, the difference is zero. This estimates variation among images of one observed class. Wrong labels can mix classes.

$$\bar z_c=\frac{1}{|L_c|}\sum_{i\in L_c} z_i,\qquad d_i=z_i-\bar z_{y_i},\qquad D=\frac1{|L|}\sum_{i\in L}d_id_i^\top.$$

Use the same full-pool feature mean for centering in step 3. Keep $\lambda=0$ and $\alpha=0.25$.

**3. Choose how strongly to rescale directions.** Let $p$ be the feature dimension and $\tau=\operatorname{tr}(D)/p$ the average variance. Shrinkage moves extreme variances toward this average. The original settings are $\lambda=0,\alpha=0.25$.

$$D_\lambda=(1-\lambda)D+\lambda\tau I,\qquad v_i=u\left(D_\lambda^{-\alpha}(z_i-\bar z)\right).$$

The implementation floors eigenvalues at $10^{-6}\tau$ for stability. At $\alpha=0$ we simply center and normalize. At $\alpha=0.5$ we apply full whitening. For example, a variance of 16 gets weight 0.5 at $\alpha=0.25$ and 0.25 at $\alpha=0.5$ without shrinkage.

**The most consistent change** keeps 13 neighbours and replaces $D^{-1/4}$ with $(D+3\tau I)^{-1}$. This is the $\lambda=0.75,\alpha=1$ curve. The factor of four cancels when we normalize. The added term limits how much a near-zero variance can amplify a direction.

**4. Build class prototypes using only labeled images.** Ignore classes with no observed labels. Predict the class of the most similar prototype.

$$\mu_c=u\left(\sum_{i\in L:y_i=c}v_i\right),\qquad \hat y_x=\arg\max_c v_x^\top\mu_c.$$

### Class covariance · Local and Global

Keep steps 1–4. Change only the final score. The original $D$ still rescales the whole pool. This extra matrix describes how examples **within one observed class** vary after that transformation.

1. For each class $c$ with $n_c>0$, compute its ordinary mean $m_c$, unit prototype $\mu_c$, and covariance $D_c$ from labeled vectors.

$$m_c=\frac{1}{n_c}\sum_{i\in L_c}v_i,\quad \mu_c=u(m_c),\quad
D_c=\frac{1}{n_c}\sum_{i\in L_c}(v_i-m_c)(v_i-m_c)^\top.$$

2. For a query vector $v$, choose the largest score below. The **exact covariance** variant uses the proposed $v^\top D_c\mu_c$. A single labeled example gives $D_c=0$, so that class always scores zero. The regularized alternatives keep an identity term to retain its original direction.

| Score | What it tests |
|---|---|
| $v^\top D_c\mu_c$ | Weight directions with larger class variation more. Also test using only the diagonal, or unit-normalizing $D_c\mu_c$. |
| $v^\top(I+\rho pD_c)\mu_c$ | Add variation to the original score. Try $\rho=0.1,1$. |
| $v^\top P_c\mu_c$ | Downweight directions with large variation. Use $P_c=(I+\rho pD_c)^{-1}$ with $\rho=0.01,0.1,1$. For a diagonal inverse use $0.1,1$. At $1$ also try normalizing $P_c\mu_c$. |
| $-\tfrac12(v-\mu_c)^\top P_c(v-\mu_c)$ | Mahalanobis distance with diagonal precision. Use only the diagonal of $D_c$ with $\rho=0.1,1,10$. Include both quadratic terms because $P_c$ varies by class. |

Here $p$ is the feature dimension. It keeps the covariance scale comparable across banks. Full inverses are computed by solving a small system over examples of the class. No large inverse needs to be stored. Ties go to the lowest observed class ID.

### Unit normalization · Local and Global

Keep the same labeled images and 13-neighbour graph. Run all $2\times2\times3=12$ settings for each original classifier.

| Stage | Choices |
|---|---|
| Input | Unit vector $z_i=u(x_i)$ or raw $z_i=x_i$. Recompute centering and $D$ with this input. |
| Labeled support | Unit $v_i=u(t_i)$ or raw $v_i=t_i$ where $t_i=D^{-1/4}(z_i-\bar z)$. |
| Class prototype | Unit $u(s_c)$, mean $s_c/n_c$, or sum $s_c$ where $s_c=\sum_{i\in L_c}v_i$. A sum gives more influence to larger classes. |

Dropping normalization of the transformed query alone multiplies every dot product by the same positive number. The winning class stays the same, so there is no duplicate curve. This reasoning concerns the dot-product rule.

Both families use **Main study**. Their reference defaults to the matching Local or Global original. Open **Scorecard** for validation picks by range and the full ranking. The study uses one synthetic draw and averages ten random selections. Five repeated controls reuse their archived scores. At most one correct image differed per checkpoint on replay.

### What each experiment changes

| Family | Change relative to original Local |
|---|---|
| Neighbour count × strength | Sweep 14 values of $k$ from 1 to 1,000, plus Global. Sweep 13 exponents from −0.25 to 1. At zero all neighborhood sizes give the same centered cosine classifier. |
| Shrinkage | Test ten shrinkage weights and four exponents on both Local and Global. Compare the same exponent at zero shrinkage to isolate the effect. |
| Covariance | Replace the 13 neighbours with random peers, use a single neighbour, pool individual pair differences, keep only the diagonal, or estimate covariance from labeled rows alone. Within-class covariance subtracts each observed class mean from its labeled vectors. Both labeled covariance controls keep the full training mean. |
| Feature transform | Omit initial normalization, feature centering or final feature normalization individually. The original cosine neighbor graph stays fixed. Raw cosine uses unit features directly. |
| Classifier | Swap in 1NN, 5NN, 10NN or inverse-distance weighted 5NN and 10NN on raw unit features, Local or Global. Plurality ties go to the nearest tied class. Also try Euclidean class means, dot products with unnormalized means, or up to two prototypes per class using ten Lloyd iterations from the first and farthest point. |
| Unlabeled pool | Keep all labels and add 0, 1, 5, 10, 25, 50 or 75 percent of the remaining pool. Recompute the mean, neighbors and covariance on that subset. Original Local is 100 percent. |
| Local + Global | Normalize each covariance to unit trace, then interpolate in 10 percent increments. The endpoints are Global and Local. |
| Adaptive radius | Replace the 13 neighbors by all other images within a Euclidean radius on unit features. If a ball is empty, use the closest other image. This classifier radius is independent of the ProbCover acquisition radius. |

### New experiments through 10,000 labels

Use the same selections and noisy labels for every comparison. Keep selecting 100 images at a time. Measure every 100 labels up to 2,000 and every 500 after that. On ImageNet50, ProbCover covers the entire pool at 9,047 images and takes unused IDs in order for the final two points.

**Ten validation leaders.** Rank the original 310 settings at 100–1,400 labels by averaging clean and symmetric validation accuracy with equal weights. Give each bank and selection method equal weight. Freeze the ten leaders. Change just one of the neighbour count, shrinkage, exponent or final feature normalization at a time. There are 182 distinct settings including the starting variants. Results previously measured under identical settings appear once.

**Choose one common setting.** Give clean and symmetric validation equal weight. Also weight the low range (100–1,400) and the extended range (2,500–10,000) equally. The best common Local variant keeps 13 neighbours and uses $\lambda=0.75,\alpha=1.25$. This is a stronger version of the previous regularized inverse. For a unit feature $z_i$ use

$$v_i=u\left((D+3\tau I)^{-5/4}(z_i-\bar z)\right).$$

**Local + Global scores.** Build prototypes in each space independently. For each class $c$ represented in the labeled set, let $s_L(c)$ and $s_G(c)$ be its two cosine similarities to the query. At budget $B$ for a dataset with $C$ possible classes, predict

$$r_B=\frac{B}{B+\beta C},\qquad \hat y=\arg\max_c\big((1-r_B)s_L(c)+r_Bs_G(c)\big).$$

Use the common Local setting above. Test Global with $\alpha$ of 0.25 or 0.4. Test $\beta$ of 5, 15, 30, 60 or 120 and fixed $r=0.5$. At $B=\beta C$, both scores receive equal weight. This test was motivated by seeing that Global improved at larger budgets. It is exploratory. The validation score uses the same two budget ranges and two regimes as before.

### Budget winners

We split the 36 common checkpoints at 2,000 and 6,000 total labels. [U-Herding, Fig. 4a](https://arxiv.org/pdf/2412.20644#page=9) uses these endpoints for supervised CIFAR-100. Our frozen-feature evaluation extends this convention to ImageNet50. The measured ranges are 100–2,000, 2,500–6,000 and 6,500–10,000. The sensitivity view moves the cutoffs to 1,400 and 3,000. Every checkpoint appears once.

1. On the selected banks, annotation conditions and acquisition methods, choose the classifier with the highest mean validation accuracy per range. Average the ten random orders first. Weight each remaining bank, method, rate and checkpoint equally within its range.
2. Report test accuracy on those same settings. For each matched comparison, subtract the higher of original Local and original Global test accuracy. This hindsight bound needs test labels and serves only to evaluate results.
3. For one rule across all budgets, select the classifier with the highest equally weighted average of the three validation means. Its parameters are fixed across budgets. A score blend can still vary its weight with the budget.
4. The observed peak shows which setting had the highest mean on the displayed split. It is descriptive. The analysis is retrospective, the budget points overlap in their labeled images, and tiny differences may reverse on new data.

### Which pieces helped?

All values below are test gains in percentage points against original Local, averaged across 100–1,400 labels, the three selection methods and available feature banks. The four symmetric rates have equal weight.

| Change | Clean | Symmetric | CIFAR-100N |
|---|---:|---:|---:|
| Use only labeled images for the whole geometry | −3.71 | −5.03 | −2.05 |
| Use all labeled images and 10% of the unlabeled images | +0.13 | +0.33 | +0.18 |
| Move 75% toward average variance, keep the old power | −0.82 | −0.98 | −0.74 |
| Use the inverse, keep the old covariance | −1.84 | −2.41 | −1.30 |
| Combine these two changes | **+0.63** | **+0.72** | **+0.41** |
| Move 50% toward average variance and use power 0.75 | +0.71 | +0.80 | +0.46 |

The 10% pool test uses the original transform. Its gains cannot be added to the gains from changing the transform. The pool is sampled once per acquisition order.

### Reading the evidence

The joint grid selected $k=100,\alpha=0.25$ using clean BYOL validation and $k=200,\alpha=0.3$ using symmetric-noise BYOL validation. These two settings were frozen before comparing the grid on test data. Validation uses extra clean held-out labels. The shortlist and per-bank test leaders are exploratory. The repeats check the shortlisted settings on two additional noise draws and new random orders, using the same benchmarks.

Training and test labels are separate. The official human condition uses the fixed CIFAR-100N vector after checking the full training order. The synthetic conditions use symmetric 20, 30, 40 and 50 percent noise. All test targets are clean.

### Fixed blend

Choose one classifier for each label regime by mean validation accuracy across all 509 settings. Average the 36 budgets equally from 100 to 10,000, with equal weight for each feature bank, acquisition method and included noise rate. This differs from the equal weight per budget range in Budget winners. Keep the chosen setting fixed when inspecting an individual feature bank or rate. Local uses 13 neighbors with $\lambda=0.75$ and $\alpha=1.25$. Global uses $\alpha=0.4$. The blend above uses $\beta=15$ for clean, 60 for symmetric and 30 for human annotations.

For the repeat check, average the two additional runs of each classifier before choosing the better of the original Local and Global in each cell. Compare the frozen blend with that reference. Each run uses the same test images. Clean and human labels stay fixed, so their repeats are only sensitive to the new random orders. The blend changes inference only.
