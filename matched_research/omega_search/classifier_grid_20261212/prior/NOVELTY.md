# What is original in the local and global prototype classifiers?

**Research judgment.** Global is an established combination and a control. Local is a candidate application of known ideas. I found no paper in the [Undermind search](https://app.undermind.ai/projects/03a44b80-f719-4564-a94a-3ac3832d195a?path=/Residual%20covariance%20and%20partial%20whitening%20for%20nearest%20class%20prototype%20classification) or targeted checks that specifies this exact end-to-end procedure. This does not establish priority. A defensible claim concerns how local geometry affects low-budget prediction under label noise. Both classifiers reuse the same labeled set.

The [initial project protocol](../../../local_evidence/PROTOCOL.md) proposed local preconditioning as a change to the final NPC classifier. It introduced global covariance as a matched control. The [portable version](../../prototype_transfer_20261211/PROTOCOL.md) froze the current cosine classifier and dropped a separate square-root preprocessing experiment. The app uses that portable version. See [geometry.py](../../../local_evidence/geometry.py) and [prototypes.py](../../../local_evidence/prototypes.py).

## The formula

For a unit-length eligible training feature \(z_i\), let \(N_i\) contain the 13 closest **other** eligible images by cosine similarity. Set \(\mu=\operatorname{mean}_i z_i\). Estimate one matrix per training pool with no labels, using either

\[
C_G=\operatorname{Cov}(z_i),\qquad
r_i=z_i-\frac1{13}\sum_{j\in N_i}z_j,\qquad C_L=\operatorname{Cov}(r_i).
\]

For either choice \(C\), apply the same transform to the original training and test features. If \(C=V\operatorname{diag}(\lambda)V^\top\), floor its eigenvalues at \(10^{-6}\operatorname{mean}(\lambda)\). Let \(u\) divide a vector by its length.

\[
h(z)=u\!\left(C^{-1/4}(z-\mu)\right),\qquad
p_c=u\!\left(\sum_{i\in L:\tilde y_i=c}h(z_i)\right),\qquad
\hat y(z)=\arg\max_{c\text{ represented}}h(z)^\top p_c.
\]

Here \(L\) is the actual fitted set after any AUM filtering. The implementation also rescales and adds back the mean before subtracting the mean again. The positive scalar cancels on normalization up to floating-point rounding. Only the matrix estimate changes. The local classifier does **not** classify the residuals or predict from 13 votes.

## Who already did what?

| Component | Primary source | Overlap and difference |
|---|---|---|
| Normalized class mean and cosine score | [Qi, Brown and Lowe, CVPR 2018, average embedding](https://arxiv.org/pdf/1712.07136#page=5) | Normalize individual embeddings, average by class and renormalize. Normalizing a sum gives the same direction as normalizing the mean. Their model imprints weights for new classes. |
| Centered nearest centroid | [Wang et al., SimpleShot, section 2](https://arxiv.org/pdf/1911.04623#page=2) | Centering, normalization, and class averages are established. SimpleShot uses Euclidean distance and a different normalization order. |
| Covariance raised to −1/4 | [Mukundan et al., Eq. 17](https://arxiv.org/pdf/1811.11147#page=5) | Their attenuated PCA whitening uses eigenvalue factors λ^(−t/2). Setting t = 1/2 gives our exponent. With all dimensions kept, rotating the result back leaves every cosine unchanged. Their application is local image descriptors. |
| Within-group whitening | [Bar-Hillel, Hertz, Shental and Weinshall, JMLR 2005, Algorithm 1](https://www.jmlr.org/papers/volume6/bar-hillel05a/bar-hillel05a.pdf#page=4) | Relevant Component Analysis pools within-group scatter and whitens. It gets grouping information from known equivalences. Our neighbors come entirely from feature similarity. |
| Whitening and cosine together | [Dehak et al., Odyssey 2010, section 2.2](https://www.isca-archive.org/odyssey_2010/dehak10_odyssey.pdf#page=2) | In speaker recognition they combine within-class covariance normalization with cosine scoring. Their covariance estimate uses speaker identities and follows a discriminant projection. |
| Unlabeled residual from a neighbor mean | [Chen, Shi and Huang, 2012, Eqs. 3 and 5](https://doi.org/10.1016/j.phpro.2012.02.289) · [full text](https://www.researchgate.net/publication/271892023_Unsupervised_Discriminant_Analysis_Based_on_the_Local_and_Non-local_Mean) | Their LUDA local scatter sums outer products of point-minus-neighbor-mean residuals on a mutual graph. They also construct a nonlocal scatter and learn a lower-dimensional projection. We use all 13 directed neighbors, center the residuals, keep every dimension and use one matrix with cosine class prototypes. |

For identical neighbors and up to an overall scale, the older uncentered scatter is \(S=n^{-1}\sum_i r_i r_i^\top\). Our covariance is \(S-\bar r\bar r^\top\). The centering correction has rank at most one. Reciprocal edges are a different change and can remove an image's entire neighborhood. For the reciprocal diagnostic, points with no reciprocal neighbor contribute no residual to the scatter. All images remain eligible for labels and prediction. There were 1,293 such points on CIFAR-100 BYOL, 1,193 on SimCLR and 3,132 on ImageNet50.

## Does the distinction matter?

**Test of the exact classifier shown in Streamlit.** On the original symmetric noise draw, the app's local classifier averaged +1.75 pp over global but only +0.06 pp over a version using Chen-style scatter. I repeated the test on two other archived annotation draws. Each uses the same MaxHerding order, the same fitted labels and the original −1/4 exponent in both arms. These 336 pairs cover three feature banks, symmetric noise at 20%, 30%, 40% and 50%, and 14 budgets from 100 through 1,400. Each cell gives strict wins and mean accuracy gain in percentage points.

| App local compared with | CIFAR-100 BYOL | CIFAR-100 SimCLR | ImageNet50 BYOL | Overall |
|---|---:|---:|---:|---:|
| App global | 112/112, +1.78 | 36/112, −0.35 | 112/112, +3.65 | 260/336, +1.70 |
| Same directed neighbors, uncentered scatter | 17/112, −0.04 | 38/112, −0.01 | 33/112, −0.02 | 88/336, −0.02 |
| Reciprocal uncentered scatter inspired by Chen et al. | 94/112, +0.15 | 68/112, +0.03 | 76/112, +0.06 | 238/336, +0.08 |

The older scatter recovers almost all the average advantage over global covariance. The case for a new covariance estimator is weak. SimCLR even favors global on average. [Scores on each draw](original_replications.csv)

### Separate test of whitening strength

A separate ablation fixed the raw MaxHerding labels and changed only the classifier transform. On the original 168 symmetric-noise comparisons, full local whitening (−1/2) beat the app's local (−1/4) at 148 and gained 0.70 percentage points. We kept the new exponent fixed and checked two previously archived independent annotation draws. The following comparisons use 100–1,400 labels, four symmetric noise rates from 20% to 50%, and both additional draws. Each cell reports strict wins / paired cases and mean change in percentage points.

| Full local whitening compared with | CIFAR-100 BYOL | CIFAR-100 SimCLR | ImageNet50 BYOL | Overall |
|---|---:|---:|---:|---:|
| App local, −1/4 | 101/112, +0.45 | 112/112, +0.66 | 97/112, +0.92 | 310/336, +0.68 |
| App global, −1/4 | 112/112, +2.23 | 77/112, +0.32 | 112/112, +4.57 | 301/336, +2.37 |
| Global, −1/2 | 112/112, +6.68 | 112/112, +3.73 | 112/112, +30.72 | 336/336, +13.71 |
| Same directed neighbors, uncentered scatter, −1/2 | 30/112, −0.02 | 63/112, +0.01 | 32/112, −0.02 | 125/336, −0.01 |
| Reciprocal uncentered scatter inspired by Chen et al., −1/2 | 97/112, +0.29 | 88/112, +0.10 | 59/112, −0.10 | 244/336, +0.10 |

The last row substitutes just the scatter estimator into our classifier. It does **not** compare against the full published LUDA pipeline. The choice of local versus global covariance matters much more than residual centering. In particular the large global full-whitening loss on ImageNet50 makes it a weak standalone comparator. The stronger global control is the one shown in the app.

Under the separate official human CIFAR-100N annotations the full local classifier beat its −1/4 parent at 14/14 BYOL budgets (+0.57 pp) and 13/14 SimCLR budgets (+0.24 pp). The same fixed vector is evaluated once per bank. The full clean training labels match before any eligible subset is taken. The test labels remain clean.

**Limitations.** Each noise draw reuses the same training pool, test set, embedding and nested budgets. The 336 differences are descriptive paired outcomes. They are not independent tests, new acquisition evidence or proof of state of the art. The app keeps its original five classifiers fixed. [Protocol](PROTOCOL.md) · [Original ablations](contrasts.csv) · [Paired summaries](replications.csv) · [Additional draw evaluator](../repeat_prior.py)
