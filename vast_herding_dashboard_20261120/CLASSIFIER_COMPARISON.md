### What changes after labeling?

**1. Fix the labeled images.** Pick an acquisition method and a budget. Copy the observed labels and image IDs into $L$. Give every classifier the same $L$. NPC first applies its original AUM filter, so the number of labels used can be smaller than the budget.

**Random · clean CIFAR-100 BYOL only.** Shuffle the 45,000 eligible training images once with seed 0. At each budget $B$, take the first $B$ images without replacement. Selection ignores features, labels and class balance. Local, Global and 1NN all use those same images. At 100 labels the shuffle covers 57 classes. At 200 labels it keeps those 100 images and adds the next 100, reaching 87 classes.

**2. Normalize each feature.** Divide the image vector by its length, $z_i=x_i/\|x_i\|$. The dot product $z_i^\top z_j$ measures cosine similarity. A larger value means closer images.

### Local and global prototypes

**3. Estimate which feature directions vary.** Use the training pool, including unlabeled images. Only this step differs between the two prototype methods.

| Method | Vectors used to estimate variation | Motivation |
|---|---|---|
| Global neighbours | $d_i=z_i$ | Reduce the influence of directions that vary across the whole pool. |
| Local neighbours | $d_i=z_i-\frac{1}{13}\sum_{t\in N_i}z_t$ | Reduce the influence of directions that vary even among similar images. |

$N_i$ contains the 13 most similar **other training images**. For each image, Local subtracts their average vector. These neighbours help estimate variation. They never vote on the test image.

**4a. Use every $d_i$ to compute one covariance matrix $D$.** For the $N$ eligible training images, first average the vectors from step 3. Then measure how their coordinates vary together.

$$\bar d=\frac1N\sum_{i=1}^N d_i,\qquad D=\frac1N\sum_{i=1}^N(d_i-\bar d)(d_i-\bar d)^\top.$$

For feature coordinates $a$ and $b$, one entry of the matrix is

$$D_{ab}=\frac1N\sum_{i=1}^N(d_{ia}-\bar d_a)(d_{ib}-\bar d_b).$$

The diagonal measures how much each coordinate varies. Off-diagonal entries measure how pairs vary together. With 512 features, $D$ has shape $512\times512$.

For example, in one dimension, if the three $d_i$ values are $-1,0,1$, then $\bar d=0$ and $D=(1+0+1)/3=2/3$.

**4b. Apply $D$ to the original normalized features.** Let $\bar z=\frac1N\sum_{i=1}^N z_i$ and $\operatorname{unit}(v)=v/\|v\|$. For every training and test image, use the same training mean $\bar z$ and the same matrix $D$.

$$v_i=\operatorname{unit}\!\left(D^{-1/4}(z_i-\bar z)\right)$$

A direction with 16 times the variance gets half the weight before normalization. To keep the inverse stable, each eigenvalue is floored at $10^{-6}$ times their mean.

**5. Build a prototype for each observed class.** Add the transformed vectors carrying that class label and normalize the sum.

$$\mu_c=\operatorname{unit}\!\left(\sum_{i\in L:\,y_i=c}v_i\right)$$

**6. Predict the closest prototype.** For test image $x$, choose the class with the highest similarity.

$$\hat y_x=\arg\max_c v_x^\top\mu_c$$

If the cat prototype scores 0.81 and the dog prototype scores 0.59, predict **cat**. Either method can win because step 3 changes the distances.

### Reference classifiers

| Classifier | Prediction on the same labeled set |
|---|---|
| 1NN | Return the label of the closest image in the original normalized features. |
| MLP | Train a neural classifier for 300 epochs with a separate validation set. Predict the class with the highest output score. |

**7. Measure accuracy.** Compare predictions to the clean test labels at every budget. Subtract the reference accuracy at that same budget to get the gain in percentage points. A change from 42% to 45% is **+3 pp**. Count strict wins and average gains over the budgets where both scores exist.

**Extended budgets.** Continue the original selections in batches of 100. Evaluate every 100 labels up to 2,000 and every 500 from 2,500 through 10,000. On ImageNet50, ProbCover reaches complete coverage at 9,047. Every remaining image has zero marginal gain. We take the smallest unused ID first. This affects the last two checkpoints. Missing measurements stay blank.
