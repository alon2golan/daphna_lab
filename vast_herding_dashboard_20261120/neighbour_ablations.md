### Same labels, different classifiers

**1. Freeze the labeled set.** For each budget from 100 to 10,000, reuse the exact MaxHerding or ProbCover prefix, or the first images in a uniform shuffle. Keep every labeled image and its observed label. Test images never influence fitting. The primary analysis uses 100–1,400 labels.

**2. Choose the vectors used for covariance.** Normalize frozen embeddings with $u(x)=x/\|x\|_2$ and write $z_i=u(x_i)$. The original Local classifier uses the 13 nearest other training images by cosine similarity. Global uses the same pool.

$$d_i^{L}=z_i-\frac1k\sum_{j\in N_k(i)}z_j, \qquad d_i^{G}=z_i.$$

$$\bar d=\frac1N\sum_i d_i,\quad D=\frac1N\sum_i(d_i-\bar d)(d_i-\bar d)^\top.$$

**3. Choose how strongly to rescale directions.** Let $p$ be the feature dimension and $\tau=\operatorname{tr}(D)/p$ the average variance. Shrinkage moves extreme variances toward this average. The original settings are $\lambda=0,\alpha=0.25$.

$$D_\lambda=(1-\lambda)D+\lambda\tau I,\qquad v_i=u\left(D_\lambda^{-\alpha}(z_i-\bar z)\right).$$

The implementation floors eigenvalues at $10^{-6}\tau$ for stability. At $\alpha=0$ we simply center and normalize. At $\alpha=0.5$ we apply full whitening. For example, a variance of 16 gets weight 0.5 at $\alpha=0.25$ and 0.25 at $\alpha=0.5$ without shrinkage.

**The most consistent change** keeps 13 neighbours and replaces $D^{-1/4}$ with $(D+3\tau I)^{-1}$. This is the $\lambda=0.75,\alpha=1$ curve. The factor of four cancels when we normalize. The added term limits how much a near-zero variance can amplify a direction.

**4. Build class prototypes using only labeled images.** Ignore classes with no observed labels. Predict the class of the most similar prototype.

$$\mu_c=u\left(\sum_{i\in L:y_i=c}v_i\right),\qquad \hat y_x=\arg\max_c v_x^\top\mu_c.$$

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
