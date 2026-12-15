### What changes after labeling?

**1. Fix the labeled images.** Pick an acquisition method and a budget. Copy the observed labels and image IDs into $L$. Give every classifier the same $L$. NPC first applies its original AUM filter, so the number of labels used can be smaller than the budget.

**2. Normalize each feature.** Divide the image vector by its length, $z_i=x_i/\|x_i\|$. The dot product $z_i^\top z_j$ measures cosine similarity. A larger value means closer images.

### Local and global prototypes

**3. Estimate which feature directions vary.** Use the training pool, including unlabeled images. Only this step differs between the two prototype methods.

| Method | Vectors used to estimate variation | Motivation |
|---|---|---|
| Global neighbors | $d_i=z_i$ | Reduce the influence of directions that vary across the whole pool. |
| Local neighbors | $d_i=z_i-\frac{1}{13}\sum_{t\in N_i}z_t$ | Reduce the influence of directions that vary even among similar images. |

$N_i$ contains the 13 most similar **other training images**. For each image, Local subtracts their average vector. These neighbors help estimate variation. They never vote on the test image.

**4. Transform all images.** Let $\bar z$ be the training mean, $D$ the covariance of the $d_i$ vectors, and $\operatorname{unit}(v)=v/\|v\|$. Apply the same training-derived transform to each training and test image.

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
| 5NN | Take the most frequent label among the five closest images. Break a tie using the closest member of a tied class. |
| MLP | Train a neural classifier for 300 epochs with a separate validation set. Predict the class with the highest output score. |

**7. Measure accuracy.** Compare predictions to the clean test labels at every budget. Subtract the reference accuracy at that same budget to get the gain in percentage points. A change from 42% to 45% is **+3 pp**. Count strict wins and average gains over the budgets where both scores exist.

With the five nearest labels dog, cat, cat, dog, cat, **1NN predicts dog** and **5NN predicts cat**. The prototype methods compare class centers instead.
