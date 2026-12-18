### What changes after labeling?

**Compare AL · Global neighbours** holds the original Global classifier fixed. For each acquisition method use its own labels at the same budget. The scorecard compares only shared budgets against the selected acquisition reference. The default is MaxHerding. The other views fix the acquisition and compare classifiers.

**1. Fix the labeled images.** Pick an acquisition method and a budget. Copy the observed labels and image IDs into $L$. Give every classifier the same $L$. NPC first applies its original AUM filter, so the number of labels used can be smaller than the budget.

**Random · all feature banks and noise conditions.** Shuffle the 45,000 eligible CIFAR-100 images or 57,847 eligible ImageNet50 images once with seed 0. At each budget $B$, take the first $B$ images without replacement. Selection ignores features, labels and class balance. Local, Global, 1NN, Itai, MLP and fully supervised ResNet-18 all use those same images. On CIFAR-100 with clean labels, at 100 labels the shuffle covers 57 classes. At 200 clean CIFAR-100 labels it keeps those 100 images and adds the next 100, reaching 87 classes.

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
| Fully supervised · Random only | Start a fresh CIFAR ResNet-18 on the same labeled raw images at each budget. Use no pretrained features. Use flips, random crops, SGD, momentum 0.9 and cosine decay from 0.1. Use 200 epochs and weight decay 0.0005 on CIFAR-100. On ImageNet50, use 90 epochs and weight decay 0.0001 with 224-pixel crops from a 256-pixel center crop. Check the same clean validation split every five epochs and test the best checkpoint. |
| Itai · protected VAST | Spread the observed labels over a training graph, then train a student MLP on observed and admitted soft labels. |

### Itai’s default protected propagation

1. On normalized training features connect every image to its 13 nearest other images. Keep an edge if either endpoint selected the other. If $r_i$ is the distance to the thirteenth neighbour, set $K_{ij}=\exp(-\|z_i-z_j\|^2/(r_i r_j))$ on edges and zero elsewhere. No test images enter the graph.
2. Add the observed labels to the evidence in the original selection order. Use a prior $\alpha=1/C$ per class for $C$ classes. A labeled image keeps its initial evidence and broadcasts its observed class throughout. For NPC only the current AUM-retained set supplies labels.
3. At each round normalize evidence $V_i$ to probabilities by dividing by the row sum. Unlabeled images with maximum probability above $\alpha+10^{-6}$ send evidence. Freeze receivers above 0.75. For an unfrozen unlabeled image $i$ update all classes simultaneously.

$$V_{ic}^{new}=\alpha+\sum_{j\in L}K_{ij}\mathbf 1[y_j=c]+\sum_{j\in S}K_{ij}(V_{jc}-\alpha).$$

Here $S$ is the sender set. Stop when the remaining receiver count stops decreasing after an initial drop, or after 50 updates.
4. Use the original Otsu and per-class confidence thresholds to admit soft targets. The student uses hard cross-entropy for observed labels plus 64 times the confidence-weighted mean KL loss on the admitted soft targets. Apply softmax to the propagated class probabilities at temperature 1 for these targets.
5. Train the original 256-hidden-unit MLP for 300 epochs. Select the best held-out validation epoch before testing. The author graph includes validation features. Validation rows supply no graph labels and never train the student. Validation labels are used for checkpoint selection. The split and seed are shared with the MLP control. These fits run on CPU. Stars show finished budgets.

**7. Measure accuracy.** Compare predictions to the clean test labels at every budget. Subtract the reference accuracy at that same budget to get the gain in percentage points. A change from 42% to 45% is **+3 pp**. Count strict wins and average gains over the budgets where both scores exist.

**Extended budgets.** Continue the original selections in batches of 100. Evaluate every 100 labels up to 2,000 and every 500 from 2,500 through 10,000. For clean CIFAR-100 BYOL and its CIFAR-100N counterpart, Random also includes 11,000 through 25,000 in steps of 1,000. On ImageNet50, ProbCover reaches complete coverage at 9,047. Every remaining image has zero marginal gain. We take the smallest unused ID first. This affects the last two checkpoints. Missing measurements stay blank.
