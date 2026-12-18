### Three combinations, three weights each

The first method **selects** the next image. The second computes **how much each target image matters**. A target is any image in the training pool. The same three weight choices apply to every row.

| Combination | Select the next image with | Build target weights with |
|---|---|---|
| **MaxHerding + ProbCover** (original) | Gaussian similarity improvement | Count uncovered neighbors |
| **ProbCover + ProbCover** | Newly covered images | Count uncovered neighbors |
| **MaxHerding + MaxHerding** | Gaussian similarity improvement | Sum Gaussian similarity improvements |

**1. Start with zero labels.** Normalize the feature vector of each image to length one. Let $d(i,j)=\lVert z_i-z_j\rVert_2$. Let $L$ be the images whose labels we already know and $Q$ be the images selected so far in this batch. Both start empty.

**2. Measure what one image adds.** For any set of centers $S$, define the gain from adding image $i$ for a single target $j$.

- **ProbCover** gives one point if $j$ lies within the radius of $i$ and is still uncovered. The radius is 0.65 for CIFAR-100. ImageNet50 offers 0.85 and 0.65. Each image is inside its own ball.

$$
O_j(S)=\mathbf 1\{\forall s\in S,\ d(s,j)\ge r\}, \qquad
P_{ij}(S)=\mathbf 1\{d(i,j)<r\}O_j(S).
$$

- **MaxHerding** gives the improvement over the most similar center so far. Its bandwidth is 1. The best similarity is zero when $S$ is empty.

$$
K_{ij}=\exp(-d(i,j)^2),\qquad
M_{ij}(S)=\max\left(0,K_{ij}-\max_{s\in S}K_{sj}\right).
$$

For example, increasing a target's best similarity from 0.60 to 0.85 earns 0.25. A candidate with similarity 0.50 earns zero.

**3. Compute uncertainty for the two uncertainty variants.** For each image $t$, sort **all** $m=|L|$ labeled images by distance to $t$. Write their observed labels in that order as $y_{(1)},\ldots,y_{(m)}$. Set aside the closest. Draw $m$ times with replacement from the remaining $m-1$. The uncertainty $u_t$ is the probability that the closest drawn image has a different label from $y_{(1)}$. The code calculates this exactly.

$$
u_t=\sum_{k=2}^{m}\mathbf 1\{y_{(k)}\ne y_{(1)}\}
\left[\left(\frac{m-k+1}{m-1}\right)^m-\left(\frac{m-k}{m-1}\right)^m\right].
$$

With labels cat, dog, cat, the prediction changes whenever the dog is drawn. Its probability is $1-(1/2)^3=0.875$. The radius does not restrict the labeled images used for this calculation.

**4. Set the target weights once per batch.** For the first 100 images use $\omega_j=1$ and go directly to step 5. After that, use the second method in the combination. Write $A_{jt}=P_{jt}(L)$ for ProbCover or $A_{jt}=M_{jt}(L)$ for MaxHerding. Compute $H_j=\sum_t A_{jt}$ over the whole pool.

| Weight | Formula | Why |
|---|---|---|
| Plain | $\omega_j=H_j$ | Favor a target that could improve coverage for many images. |
| Uncertain neighbors | $\omega_j=H_j+\sum_t A_{jt}u_t$ | Give more influence to each neighbor whose prediction is fragile. |
| Uncertain center | $\omega_j=H_j+H_j u_j$ | Give more influence to the target when its own prediction is fragile. |

If two images contribute 1 each, with uncertainties 0.1 and 0.8 and center uncertainty 0.3, the three weights are **2, 2.9 and 2.6**. If the Gaussian gains are 0.4 and 0.2 instead, they are **0.6, 0.8 and 0.78**. If every target weight is zero, use unit weights.

**5. Choose 100 distinct images.** Use the first method in the combination. Write $B=M$ for MaxHerding or $B=P$ for ProbCover. Pick the available image giving the largest weighted gain.

$$
i^*=\arg\max_{i\notin L\cup Q}\sum_j\omega_j B_{ij}(L\cup Q).
$$

Add $i^*$ to $Q$ immediately. Recompute the gains for the next pick while keeping $\omega$ fixed. For example, a gain of 0.25 on a target of weight 2.6 contributes 0.65 to the candidate score. The image just selected counts toward coverage even though its label is still unknown.

**6. Get the labels.** After 100 picks, observe the labels for $Q$, set $L\leftarrow L\cup Q$, then empty $Q$. Evaluate an MLP and cosine 1NN on all labeled images against clean test labels. Repeat from step 3 through 2,000 labels. The scorecard compares all 20 budgets on the same feature bank, label vector and seed.

### Four references

All four start with zero labels. They use the same feature bank, label vector, seed and total annotation budget. The two plots evaluate each selection with the same 300-epoch MLP and cosine 1NN. The original NPC linear score is available separately under **NPC retained labels and original linear classifier**.

| Reference | Step-by-step difference from the nine variants |
|---|---|
| **MaxHerding** | Set $B=M$ and $\omega_j=1$ in every batch. Each target earns exactly its similarity improvement. |
| **ProbCover** | Set $B=P$ and $\omega_j=1$ in every batch. Pick the ball that adds the most uncovered images. It uses the radius selected above the plots. |
| **U-Herding** | After the first batch, train the acquisition classifier on labeled images. Calibrate its predictions. For target $j$, take the two largest class probabilities $p_1\ge p_2$ and set $\omega_j=1-(p_1-p_2)$. With 0.50 and 0.35, the weight is 0.85. Select with $M$. The full-pool version uses $h=1$. The authors’ version samples candidates (up to 35,000) and sets $h$ to the smallest positive labeled pair distance after the cold start, with $K_{ij}=\exp(-d(i,j)^2/h^2)$. The protocol control chooses one trajectory at a time. |
| **Netta’s NPC** | Use ProbCover at the original run’s fixed radius 0.65. After each round, train on the observed labels. For label $y_i$, average its score minus the highest competing score over training epochs, $\mathrm{AUM}_i=T^{-1}\sum_e[f_e(i,y_i)-\max_{c\ne y_i}f_e(i,c)]$. Apply the released LowBudgetAUM filter. Only retained labels supply coverage centers and train both classifiers. All labeled images still count against the budget. No rechecks. |

The original ImageNet50 NPC run retained no labels at 1,600 under 50% asymmetric noise. Later scores are absent. Only paired observations count toward the scorecard. The ImageNet50 radius 0.85 was chosen using clean test results. Treat gains on this sweep as exploratory.
