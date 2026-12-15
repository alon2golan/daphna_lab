### What the comparison tests

**1. Freeze the selection.** At a budget of $B$ labels, load the same images, observed labels and frozen BYOL or SimCLR vectors for every classifier. For NPC, use the original AUM mask. Call the remaining labeled set $L$. Use all eligible training vectors $T$ for unsupervised statistics when required.

**2. For the six prototype classifiers, build one mean per represented class.** Let $x$ denote an original feature vector, $u(x)=x/\|x\|_2$, $L_c$ the examples labeled $c$ and $n_c=|L_c|$. Each prototype classifier chooses a transform $f$ and compares a test vector $q$ to

$$m_c=\frac{1}{n_c}\sum_{i\in L_c} f(x_i).$$

**3. Apply exactly one of these decision rules.** The first three rules come from the cited papers. We use the same frozen feature banks throughout, without training a meta-learner, adapting an encoder per task or refining classes with the test set.

| Classifier | Feature $f(x)$ | Which class wins? |
|---|---|---|
| [SimpleShot · CL2N](https://github.com/mileyan/simple_shot/blob/master/src/train.py#L444-L459) | $u(x-\bar x_T)$ | Smallest squared Euclidean distance to $m_c$. Keep the mean's length. |
| [ProtoNet](https://arxiv.org/pdf/1703.05175#page=3) | $x$ | Smallest squared Euclidean distance to $m_c$ in the original features. |
| [Simple CNAPS](https://github.com/plai-group/simple-cnaps/blob/master/simple-cnaps-src/simple_cnaps.py#L118-L178) | $x$ | Smallest class-specific covariance-adjusted distance below. |
| Cosine without whitening | $u(z-\bar z_T)$ with $z=u(x)$ | Largest dot product with $u(m_c)$. |
| Global neighbours | $u(C_G^{-1/4}(z-\bar z_T))$ | Largest dot product with $u(m_c)$. |
| **Local neighbours** | $u(C_L^{-1/4}(z-\bar z_T))$ | Largest dot product with $u(m_c)$. |
| 1NN | $u(x)$ | Return the observed label of the single closest example in $L$ by cosine similarity. |
| MLP | $x$ | Train the original neural classifier for 300 epochs on $L$. Use the separate clean validation set to choose the checkpoint, then predict the class with the highest output score. |

MLP and 1NN skip step 2. The scorecard compares each classifier with Local only at budgets where both have a recorded score.

#### Simple CNAPS

Estimate $S$ from all labeled features in $L$ and $S_c$ from just $L_c$. Use the sample covariance with denominator $n-1$. More examples give the class covariance more influence.

$$\lambda_c=\frac{n_c}{n_c+1},\qquad Q_c=I+\lambda_c S_c+(1-\lambda_c)S.$$

$$\hat y=\arg\min_c(q-m_c)^\top Q_c^{-1}(q-m_c).$$

For a singleton class, the released code returns the sample variance across that vector's coordinates and broadcasts the scalar to every entry of $S_c$. For two labeled cats, $\lambda_{cat}=2/3$. The identity term stabilizes the inverse.

#### Local and Global neighbours

**Choose the vectors $d_i$.** Let $z_i=u(x_i)$. Global uses $d_i=z_i$. Local finds the 13 most similar **other training images** by cosine similarity, ignores their labels and subtracts their average.

$$d_i^{\rm Local}=z_i-\frac{1}{13}\sum_{j\in N_{13}(i)}z_j.$$

**Compute the covariance $D$ from the chosen $d_i$ vectors.** With $N$ eligible training images, compute

$$\bar d=\frac1N\sum_{i=1}^N d_i,\qquad D=\frac1N\sum_{i=1}^N(d_i-\bar d)(d_i-\bar d)^\top.$$

For feature coordinates $a$ and $b$, one entry of this matrix is

$$D_{ab}=\frac1N\sum_{i=1}^N(d_{ia}-\bar d_a)(d_{ib}-\bar d_b).$$

With 512 features, $D$ has shape $512\times512$. Its diagonal measures how much each coordinate varies.

**Apply the transform.** This $D$ is $C_G$ for Global and $C_L$ for Local in the table. Transform the original normalized features of every training and test image using the training mean $\bar z_T$.

$$f(x)=u\!\left(D^{-1/4}(u(x)-\bar z_T)\right).$$

Floor the eigenvalues of $D$ at $10^{-6}$ times their mean before raising them to $-1/4$. A direction with 16 times the variance gets half the weight before normalization. Compare Local with Global to isolate the covariance estimate. Compare Local with Cosine without whitening to isolate the entire covariance correction.

**4. Score on the original clean test set.** If Local predicts 46% correctly and SimpleShot predicts 43% on the same labeled set, the gain is **+3 percentage points**. The scorecard counts strict wins over matched budgets. Budget points reuse images and labels, so they are correlated.

**Scope.** These are comparisons of classifier rules. Bae, Bateni and Pezeshkpour studied active few-shot learning with different training protocols. Simple CNAPS is the inductive variant. We reuse the same rule when two papers share it. The clean, synthetic and official CIFAR-100N human-label conditions are separate.

**Extended budgets.** Continue the original selections in batches of 100. Evaluate every 100 labels up to 2,000 and every 500 from 2,500 through 10,000. On ImageNet50, ProbCover reaches complete coverage at 9,047. Every remaining image has zero marginal gain. We take the smallest unused ID first. This affects the last two checkpoints. Missing measurements stay blank.
