**Shared starting point.** Each arm starts with zero labels and the same 50,000 CIFAR-100 training features, noisy annotator and seed. The classifier sees only acquired observations. Each confirmation uses fresh annotation and acquisition seeds. All seeds and pilots share the same 10,000 test images. Symmetric noise picks a uniformly wrong class. Asymmetric noise flips to the next class in the lab's fixed five-class superclass cycle. The rates are 30%, 40% and 50%.

1. Normalize BYOL features for acquisition. Around each training image $i$, form the ball $D_i=\{x:\|z_i-z_x\|_2<0.65\}$.
2. Each round buys 100 noisy labels. Start from the points covered by all previously AUM-kept centers. Pick the eligible center covering the most still-uncovered points. Mark its ball covered for the rest of this batch. Resolve ties with the release's seeded draw.
3. Run the original NPC internal AUM refresh and outer LowBudgetAUM pass. The detector fits a 101-class linear model for 40 epochs. It adds $\lceil |L|/100\rceil$ threshold images from the unqueried pool with the extra class. For each queried example, average the observed-class logit minus the strongest rival logit over training visits. Keep $K=\{i:a_i\ge P_{80}(a_{\rm fake})\}$. Only kept centers count as previously covered in the next batch.
4. At each requested budget, stock NPC fits its 500-epoch supervised linear classifier on the raw BYOL features and observed labels in $K$. Predict the class with the largest logit. [Shafir et al., paper](https://arxiv.org/abs/2504.04506) · [Pinned implementation](https://github.com/nettashafir/active_learning_with_label_noise/tree/733651bb0943a96392895103eb2ffc4e99a7c7d1)

## Degree-weighted acquisition

**Only step 2 changes.** Let $d_x=\sum_j \mathbf{1}[x\in D_j]$ count all original radius balls containing image $x$. Let $U_i$ be the still-uncovered targets in candidate $i$'s ball.

| Step | Released NPC | Degree-weighted NPC |
|---|---|---|
| 1 | Build the fixed-radius graph. | Same graph. **Count $d_x$ for every target before removing the covered points in this round.** |
| 2 | Select $\arg\max_i \sum_{x\in U_i}1$. | **Select $\arg\max_i\sum_{x\in U_i}d_x$.** |
| 3 | Buy the selected noisy label. Remove its covered targets. Repeat for a batch of 100. | Same. |
| 4 | Run AUM and fit the released linear classifier. | Same. |

The new score counts pairs $(x,j)$ such that the candidate covers a fresh target $x$ and $j$ also covers $x$. A ball containing three fresh images of degree 2 scores 6. A ball containing two fresh images of degree 5 scores 10. Ordinary NPC would choose the first ball. Degree weighting chooses the second. The candidate can buy different images while both arms draw from the same noisy annotator. Released Weighted NPC is a separate published comparator that uses estimated label noise.

The three-seed confirmation lost 0.90 pp against NPC across the 24 later-budget noisy settings and won 3/24.

## Inverse-degree acquisition

**Only step 2 changes.** Let $U_i$ be the targets in candidate $i$'s ball that are still uncovered. Let $d_x$ count all original balls containing target $x$, including its own.

| Released NPC | Inverse-degree NPC |
|---|---|
| Build the radius graph. | Build the same radius graph. **Count the incoming edges to each target.** |
| Pick $i=\arg\max_i\sum_{x\in U_i}1$. | **Pick $i=\arg\max_i\sum_{x\in U_i}1/d_x$.** |
| Buy its label, mark its targets covered, run AUM and train the released classifier. | Buy its label, mark its targets covered, run AUM and train the released classifier. |

If five centers could cover $x$, any particular one has probability $1/5$ of being the first in random order. Ten new targets with ten covering centers each give credit 1 in total. Three with two centers each give credit 1.5. The second candidate wins under the new rule. The two methods can buy different images. **Released Weighted NPC** is the authors' separate comparator. It downweights demand in neighborhoods of predicted noisy labels.

## Released linear classifier

**Only the feature supplied to step 4 changes.** Every seed pair uses the same $K$, labels, initialization, optimizer and minibatch sequence.

| Released NPC | Local covariance |
|---|---|
| Use raw feature $x$ to train and test. | **For each train image subtract the mean raw feature of its 13 closest cosine neighbors, excluding itself. Estimate $C$ as the covariance of those residuals.** |
| Feed $x$ to the linear model. | **Feed $\mu+s(x-\mu)C^{-1/4}$ to the same model.** Here $\mu$ is the training mean and $s$ preserves training RMS distance to it. |
| Train for 500 epochs and take the highest test logit. | Train for 500 epochs and take the highest test logit. |

An eigen-direction with 16 times the residual variance gets half the scale. A global covariance control uses the same transform and scale, with deviations from the overall mean. The covariance floor is $10^{-6}$ times its mean eigenvalue. Test images never enter the covariance. Whitening has earlier metric-learning precedents. [Relevant Component Analysis](https://www.jmlr.org/papers/v6/bar-hillel05a.html)

## Class prototypes

**Only step 4 changes.** NPC selects the same images and runs AUM on the same observed labels. In the authors’ release, a round of 100 images on CIFAR-100 contains one share of 100. On ImageNet50 it contains two shares of 50. AUM sees the first 50 observed labels before NPC selects the second 50. Replace its final linear classifier with one vector per observed class. Below, $K$ contains the examples kept by AUM, $x$ is one BYOL feature vector and $\mathrm{unit}(v)=v/\|v\|_2$.

| Step | Centered angular control | Hellinger + local covariance |
|---|---|---|
| 1 | $u=x/\|x\|_2$. | **For nonnegative activations use $u_j=\sqrt{x_j/\sum_k x_k}$.** |
| 2 | Compute training mean $m$ of $u$. Set $v=\mathrm{unit}(u-m)$. | **Estimate $C$ from training residuals $u_i-\mathrm{mean}_{j\in N_{13}(i)}u_j$. Use $v=\mathrm{unit}((u-m)C^{-1/4})$.** Neighbors come from the original frozen cosine graph. |
| 3 | For each observed class $c$, set $p_c=\mathrm{unit}(\sum_{i\in K:\tilde y_i=c}v_i)$. | Same class direction. |
| 4 | Predict $\arg\max_c v_{\rm test}^\top p_c$. | Same decision. Classes with zero retained labels have no prototype. |

For a unit direction $a$, $a^\top C a$ is the variance of the error in predicting $a^\top u_i$ from its neighbors. If that variance is $\lambda$, multiplying by $\lambda^{-1/4}$ leaves residual variance $\sqrt{\lambda}$ before final unit normalization. This links the rule to local reconstruction error. Neighborhood Preserving Embedding also studies this error using fitted neighbor weights and a low-dimensional projection. [He et al.](https://doi.org/10.1109/ICCV.2005.167)

**Example.** Suppose similar images have 16 times as much variance in one feature direction as in another. The inverse fourth root gives the first direction half the weight. If three retained images say “cat,” average their transformed directions to make the cat prototype. If a new image has cosine similarity 0.82 to cat and 0.71 to dog, it chooses cat when those are the only two observed classes.

**Closest control.** Keep the square root, class prototypes and prediction rule. Replace the residual covariance with $C=\mathrm{Cov}(u_i)$ over the same training images. The local-versus-global difference measures the value of the neighboring images. The broad comparison also reports the original NPC classifier, the released Weighted NPC with its own acquisitions, and 1NN on the exact same NPC labels.

**Paired result.** For 100–400 labels at symmetric 30%, 40% and 50% noise, the local metric averaged 36.20% accuracy, global 34.82% and released NPC 27.59%. Local beat global in 12/12 settings. Eleven gains cleared one percentage point. On the broader 400–2,000-label grid the mean local gain was 0.52 pp. Choose **Accuracy vs. reference** to inspect each budget.

The square-root dot product measures overlap between two activation distributions. The covariance step downweights directions that fluctuate among similar training images. The Hellinger control omits the covariance. The global control uses ordinary covariance instead of neighbor residuals. SimpleShot CL2N uses raw-train-mean centering, unit examples and Euclidean distance to the **unnormalized** mean of each class's retained features. Hu et al.’s published inductive PT+NCM maps each raw vector to $\mathrm{unit}(\sqrt{x+10^{-6}})$ and chooses the nearest Euclidean class mean. We ran this rule on the same NPC-retained labels. Power transforms and covariance-based metrics have published precedents. The component tested here estimates covariance from each unlabeled image’s deviation from its 13 nearest neighbors. Cosine 1NN directly copies the closest retained example. Raw six-hop counts test-to-train paths to retained labels. [Hu et al., PT+NCM](https://arxiv.org/html/2006.03806) · [Relevant Component Analysis](https://www.jmlr.org/papers/v6/bar-hillel05a.html) · [SimpleShot](https://arxiv.org/abs/1911.04623) · [Author implementation](https://github.com/mileyan/simple_shot/blob/91c262718fe66837c6f6e90b831fca96123654b4/src/train.py#L481)

**Cross-dataset classifier.** Use the normalized original feature $u=x/\|x\|$ on every bank. Follow steps 2–4 in the local covariance column. The matched control uses the same features, labeled images and classifier, with $C=\mathrm{Cov}(u)$. Both predict each test image using only the mean and covariance learned from eligible training images. The square-root version is a separate comparison on nonnegative features. In the cross-dataset scorecard, “Strongest available at each budget” takes the maximum of the available published controls for that budget. The reference coverage table shows precisely which methods have results.

**MaxHerding with a local prototype classifier.**

1. **Select labels using original MaxHerding.** Let $z_i$ be a unit image feature. Set $K_{ij}=\exp(-\|z_i-z_j\|^2)$ and start with $c_j=0$. Choose the available image $i$ maximizing $\sum_j\max(K_{ij}-c_j,0)$. Update $c_j\gets\max(c_j,K_{ij})$. Obtain ordinary labels in batches of 100. Use every observed label.
2. **Learn a metric from the unlabeled pool.** For each eligible image subtract the average feature of its 13 closest other images, $r_i=z_i-\operatorname{mean}_{k\in N_{13}(i)} z_k$. Set $C=\operatorname{Cov}(r_i)$. The global control uses $C=\operatorname{Cov}(z_i)$. Transform each training or test image to $v_i=\mathrm{unit}((z_i-\bar z)C^{-1/4})$, using training statistics and the same eigenvalue floor in both arms.
3. **Replace the evaluation classifier.** For each observed class, sum its labeled vectors and normalize, $p_c=\mathrm{unit}(\sum_{i:y_i=c}v_i)$. Predict the class maximizing $v_{\rm test}^{\top}p_c$. The original MaxHerding comparison trains the native 300-epoch MLP on the very same selected images. The local and global prototype comparisons change only the estimate of $C$.

Earlier image-analysis methods estimated noise covariance using differences between nearby pixels. Here the neighbors are other training images in a frozen feature space. The fourth-root scaling and cosine class prototypes define the classifier evaluated in these runs. [Green et al., noise-adjusted image transforms](https://home.cis.rit.edu/~cnspci/references/dip/green1988.pdf) · [Nielsen, neighboring-pixel covariance estimate](https://www2.imm.dtu.dk/pubdb/edoc/imm3088.pdf#page=5)

A direction that varies 16 times as much among neighboring images gets half the weight. The classifier therefore uses directions that stay more consistent among similar images. This intervention changes how labels are used for prediction. The acquisition order is identical at every budget.

**Why averaging can help with symmetric noise.** Suppose all $C$ classes are equally frequent and a corrupted label is replaced uniformly by a different class. Write $m_c$ for the true average feature of class $c$ and $m$ for the average across all classes. At noise rate $q$, the average for observed class $c$, minus $m$, equals $(1-Cq/(C-1))(m_c-m)$ in expectation. At 40% noise and 100 classes, about 60% of the centered class signal survives. A single noisy label can be wrong while many such vectors still point toward the true class on average. A selected set can have unequal class frequencies, especially at 100 labels. The formula gives intuition under the stated assumptions; the paired runs measure what actually happened.

**Same classifier across selectors.** First run each acquisition with its own ordinary labels. Apply steps 2 and 3 above to its labeled images. To test a family, take the lowest prototype accuracy among its members at each budget, then subtract the highest accuracy among the reference methods at that same budget. A positive result means every tested family member won that cell.


**Choosing the covariance from the observed labels.** For each of the two covariance choices, hide labeled image $i$'s label and form each class prototype from the other labeled images. Predict $i$ and count how many hidden observations are predicted correctly. Choose local covariance only if its count exceeds the global count. Use the winner with all labeled images to predict each test image. For example, if the two counts are 61 and 57 at a budget of 100, choose the geometry with 61 agreements. Under independent uniform symmetric corruption below chance level, differences in expected agreement with a hidden noisy label preserve the sign of differences in agreement with its true label. The procedure uses the observed labels only.

## Rival-margin recentering

**Only the final predictor changes from released NPC.** Compare three decisions on the same retained examples.

| Step | Cosine 1NN | Unweighted recentering | Rival-margin recentering |
|---|---|---|---|
| 1 | Normalize BYOL features. | Same. | Same. |
| 2 | Use retained images as class-labeled centers. | **Assign every training image to its closest retained center.** | Same assignment. |
| 3 | Keep the original center. | **Replace each center by the unit sum of its assigned images.** | **Weight each assigned image by its cosine lead over its nearest center of another observed class before summing.** |
| 4 | Return the class of the nearest center. | Same, using updated centers. | Same, using updated centers. |

For an image scoring 0.82 for its owner and 0.79 for the nearest competing class, the weight is 0.03. One scoring 0.82 and 0.42 receives 0.40. Recenter once using training images. An empty or zero-weight center keeps its original feature. Prototype refinement has substantial prior work. [Ren et al.](https://mengyeren.com/research/2018/meta-learning-for-semi-supervised-few-shot-classification/)
