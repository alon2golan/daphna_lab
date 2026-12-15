### What changes when we choose an image?

An image we could label is a **candidate** $i$. Every training image is a **target** $j$ that might benefit from that label. A candidate can help many targets. **From the second batch onward we change the weight of each target in the same selection formula.** The classifier used to measure accuracy stays the same within each pair.

| Method | Target weight $\omega_j$ | What gets priority |
|---|---|---|
| ProbCover | $1$ | Cover many new targets within a fixed radius |
| MaxHerding | $1$ | Improve the similarity of targets to their nearest selected image |
| U-Herding | $1-p_{(1)}+p_{(2)}$ | Targets where the top two classifier probabilities are close |
| **Prototype Regret** | $R_j$ | Targets where a consistent local vote challenges the classifier |
| **Shared Prototype Regret** | $S_j R_j$ | The same disagreement, when coverage improvements also help neighbors |
| **Brier regret** | $\tfrac12\sum_c(p_j(c)-q_j(c))^2$ | Disagreement across the entire distribution of class probabilities |

### 1. Run the original selector

Start with zero labeled images. Normalize each training feature $x_j$ to length one, $z_j=x_j/\|x_j\|$. Let $L$ hold images whose labels are known and $A$ hold images selected for the current batch. Both start empty.

Choose the similarity $K_{ij}$ from the parent method.

- **ProbCover** gives a target one vote inside the ball and zero outside. Use $\delta=0.65$ for CIFAR-100 and $0.85$ for ImageNet50. The main experiments chose the radius using clean pilot test accuracy. Barlow Twins and MoCo kept the fixed 0.65 radius.
- **MaxHerding** uses a smooth Gaussian with bandwidth $h=1$. Closer images receive more credit.

$$
K_{ij}^{\text{PC}}=\mathbf{1}\{\|z_i-z_j\|<\delta\},\qquad
K_{ij}^{\text{Max}}=\exp(-\|z_i-z_j\|^2).
$$

Let $C_j$ be the highest similarity to any image in $L\cup A$. Initially $C_j=0$. The extra coverage candidate $i$ could give target $j$ is $[K_{ij}-C_j]_+$, where $[x]_+=\max(0,x)$.

$$
i^*=\arg\max_{i\notin L\cup A}\sum_j \omega_j [K_{ij}-C_j]_+ .
$$

Choose one image. Immediately add it to $A$ and set $C_j\leftarrow\max(C_j,K_{i^*j})$ for every target. Its label stays hidden until the batch is complete. Repeat until $A$ has 100 images. Get their ordinary labels once, move the batch into $L$ and empty $A$.

**The first 100 are identical to the parent.** Plain ProbCover and MaxHerding keep $\omega_j=1$ in every batch. The following steps calculate the new weight for each later batch.

### 2. Get the classifier prediction $p_j$

Train the acquisition MLP with the labeled data and calibrate its probabilities using the original temperature scaling procedure. If $a_j(c)$ is its output score for class $c$ and $T$ the fitted temperature, then

$$
p_j(c)=\frac{\exp(a_j(c)/T)}{\sum_b\exp(a_j(b)/T)} .
$$

For example, $p_j=(0.30,0.70)$ means 30% cat and 70% dog.

### 3. Get a second estimate from nearby images

**Build a class prototype**, a vector representing the typical labeled image of each class. Use the same labels as the MLP. The two estimates share their training data.

1. Find the 13 closest **other** training images to $j$ by cosine similarity $z_j^\top z_t$. Call this set $N_j$. Neighbors may be unlabeled or outside the ProbCover ball.
2. For each image, subtract its neighbors' mean feature. Compute the covariance $D$ of these differences over the training pool. This measures which feature directions vary even among close neighbors.
3. Downweight those directions. Here $\bar z$ is the training mean and $\operatorname{unit}(v)=v/\|v\|$. Floor the eigenvalues of $D$ at $10^{-6}$ times their mean before applying the power.

$$
d_j=z_j-\frac1{13}\sum_{t\in N_j} z_t,\qquad
D=\operatorname{Cov}_j(d_j),\qquad
v_j=\operatorname{unit}\!\left(D^{-1/4}(z_j-\bar z)\right).
$$

4. For each observed class $c$, normalize the sum of its labeled vectors. Assign each neighbor the class whose prototype has the largest cosine similarity. Count those **predicted** classes to get $q_j$.

$$
\mu_c=\operatorname{unit}\!\left(\sum_{i\in L:y_i=c}v_i\right),\qquad
\hat c_t=\arg\max_c v_t^\top\mu_c,\qquad
q_j(c)=\frac1{13}\sum_{t\in N_j}\mathbf1\{\hat c_t=c\}.
$$

If 10 neighbors vote cat and three vote dog, $q_j=(10/13,3/13)$. No extra annotations are used.

### 4. Calculate Prototype Regret

Drawing one prediction from $p_j$ and one vote from $q_j$ gives disagreement probability $1-p_j^\top q_j$. Always predicting the most frequent local class would disagree with probability $1-\max_c q_j(c)$. Their difference is the **regret**.

$$
R_j=\max_c q_j(c)-\sum_c p_j(c)q_j(c).
$$

For the cat and dog example, $R_j=10/13-(0.30\cdot10/13+0.70\cdot3/13)=0.377$. If the classifier put 90% on cat, regret would fall to 0.054. **Plain Prototype Regret uses $\omega_j=R_j$.**

### 5. For Shared Prototype Regret, calculate $S_j$

Ask how often the same new center can improve coverage of both $j$ and a random neighbor $t$. Use the coverage at the **start of the batch**. Let $U$ be the available candidates.

$$
S_j=\frac{\sum_{t\in N_j}\sum_{i\in U}
[\min(K_{ij},K_{it})-\max(C_j,C_t)]_+}
{13\sum_{i\in U}[K_{ij}-C_j]_+},\qquad
\omega_j=S_jR_j .
$$

- **ProbCover** counts shared new coverage. If four centers could newly cover $j$, there are $4\cdot13=52$ center–neighbor pairs. If 39 also newly cover the neighbor, $S_j=39/52=0.75$.
- **MaxHerding** measures the overlap of improvements. If a center raises coverage from 0.4 to 0.8 for $j$ and from 0.6 to 0.9 for $t$, they share the interval from 0.6 to 0.8. That contributes 0.2 to the numerator for this pair.

A target with zero remaining gain contributes nothing. If the entire sharing vector vanishes, use unit sharing.

### 6. Select the next batch

Freeze the weights during this batch. Update coverage after **every** choice. At the next batch, recompute the weights from this method’s own labeled set.

| In the ProbCover example | New targets | Plain score | Shared regret score |
|---|---:|---:|---:|
| Image A | 2 targets like the cat example | 2 | $2(0.75)(0.377)=0.566$ |
| Image B | 3 easy targets of weight 0.10 | 3 | $3(0.10)=0.30$ |

**ProbCover chooses B. Shared Prototype Regret chooses A.** The two methods spend the same label budget.

    L = empty set, C = all zeros
    repeat 14 times
        if L is empty or using plain ProbCover or MaxHerding
            use unit weights
        otherwise
            fit the acquisition classifier and prototypes using L
            compute p, q and the chosen weight for every target
        repeat 100 times
            select the available candidate with the largest weighted gain
            remove that candidate from availability and update C
        label the batch once and add all 100 images to L
        evaluate the selected set using the original MLP and cosine 1NN

The evaluation MLP trains for 300 epochs on all labeled images. Cosine 1NN predicts the label of the closest labeled image. The prototypes guide acquisition only. No clean rechecks or AUM filtering enter these two families.

### Other weights in the pilot

Write $m=\max_c q_j(c)$ and $p_{(1)},p_{(2)}$ for the two largest probabilities. Let $r$ be the mean of the remaining probabilities. Define $u=2(p_{(2)}-r)/(p_{(1)}+p_{(2)}-2r)$, taking 1 at a tie, and $g=u(2-u)$.

| Variant | Weight | Motivation |
|---|---|---|
| Total disagreement | $1-p_j^\top q_j$ | Include disagreement caused by mixed votes |
| Conditional regret | $R_j+(1-m)g$ | Use classifier uncertainty when the votes split |
| Shared regret including self | $(1+13S_j)R_j/14$ | Count the target itself |
| Direct uncertainty + shared regret | $(u+13S_jR_j)/14$ | Give the target its own uncertainty vote |
| Uncertainty when coverage is unshared | $S_jR_j+(1-S_j)g/2$ | Retain uncertainty for isolated improvements |
| Brier regret | $B_j=\frac12\sum_c(p_j(c)-q_j(c))^2$ | Measure full probability disagreement, about 0.220 for the cat example |
| Distinct-neighbor Brier regret | $[B_j-(1-\sum_c q_j(c)^2)/24]_+$ | Correct for estimating votes from only 13 neighbors, about 0.205 in the example |

### How to read the controls

**Full-pool U-Herding** uses the fixed Gaussian and the classifier margin weight. **Released U-Herding** samples up to 35,000 candidates and adapts bandwidth after the first batch. Its pilot variants retain those settings and replace the original margin weight. The released shared-coverage calculation uses the sampled target pool. **NPC, weighted NPC and TypiClust** are extra end-to-end pilot references. NPC uses its own filtered classifier.

A high score estimates useful disagreement. It cannot guarantee a higher test accuracy. For fixed nonnegative weights, coverage only rises within the batch, so each remaining candidate’s marginal gain can only decrease.
