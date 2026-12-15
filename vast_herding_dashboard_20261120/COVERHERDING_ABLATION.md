### Two ways to revisit a region with a doubtful label

**Disagreement · diminishing votes** gave the largest average improvement in the symmetric-noise 1NN repeats. It discounts **All-target disagreement** each time a labeled image covers the target. **Reopen on direct disagreement** is the simplest alternative. These rules change which training images get labeled. They use each observed label once and keep every labeled image.

The shared calculation is below. At step 5, a standard ProbCover target stops voting as soon as one labeled image covers it. The two new rules let a covered target vote again if the evidence conflicts with its nearest label. Every image selected in the current batch still covers its ball immediately.

For any target $j$ define $R_j$ as its vote at the start of the batch. Set $R_j=0$ for already labeled targets. The score for an available candidate is the sum of these votes inside its ball, excluding targets already covered by $Q$, the current batch. Write $O_j(S)=1$ if no ball from set $S$ contains $j$, and 0 otherwise. Let $n_j$ count the balls from labeled images that contain $j$. Let $a_j$ be the nearest labeled image’s class. Write $E_j=1$ if the nearest prototype predicts another class, and 0 otherwise. Of the 13 nearest training images, $v_j(a_j)$ counts those whose prototype prediction agrees with $a_j$.

$$i^*=\arg\max_{i\notin L\cup Q}\sum_{j\in B_i}O_j(Q)R_j.$$

| Rule | Initial vote $R_j$ for an unlabeled target |
|---|---|
| ProbCover | $O_j(L)$ |
| Neighbor disagreement | $O_j(L)(13-v_j(a_j))$ |
| **All-target disagreement** | **$13-v_j(a_j)$**, including previously covered targets |
| **Disagreement · diminishing votes** | $(13-v_j(a_j))/(1+n_j)$ |
| **Reopen on direct disagreement** | **$\max(O_j(L),E_j)$**, one vote if uncovered or disputed |
| Reopen by neighbor disagreement | 13 if uncovered, otherwise $13-v_j(a_j)$ |
| Reopen by raw gap / Reopen by local gap | 13 if uncovered, otherwise $D_j$ using raw or local features |
| All-target local gap | $D_j$ using local features |

For example, a covered image has a cat as its nearest label. Its own class prototype predicts dog, and 10 of its 13 neighbors predict a class other than cat. ProbCover gives it zero votes. All-target disagreement gives it 10. Direct reopening gives it one. These votes favor **another unlabeled image** in the region.

### Shared calculation and original controls

ProbCover chooses the image whose ball contains the largest number of still-uncovered targets. **We change the target vote.** The radius, features, eligible images, annotation vector and batch size stay fixed. The classifier used after selection stays fixed within each comparison. No label is checked twice.

1. Normalize each image feature $x_i$ to unit length. Start with no labels. Select the same first 100 images as plain ProbCover. Let $L$ be the set already labeled and $Q$ the images picked so far in the next batch.
2. For each class $c$ we have seen, average its labeled vectors and normalize the result to unit length. This vector is its **prototype**. Assign every training image to the prototype with the largest dot product. This provisional class is a prediction. Use only the observed labels in $L$.

$$m_c=\mathrm{unit}\left(\sum_{i\in L:y_i=c}z_i\right),\quad s_{tc}=z_t^\top m_c,\quad p_t=\arg\max_c s_{tc}.$$

3. For each target $j$, find the closest labeled image in raw cosine similarity and call its label $a_j$. Take the 13 closest **other training images** in the same raw features, labeled or unlabeled. Count the predicted classes among these 13 images.

$$v_j(c)=\sum_{t\in N_{13}(j)}\mathbf1[p_t=c],\quad V_j=\max_c v_j(c),\quad D_j=V_j-v_j(a_j).$$

4. Compute weights once per batch. Two starting points are **Neighbor disagreement**, $\omega_j=13-v_j(a_j)$, and **Local prototype gap**, $\omega_j=D_j$ with the local transform below. The former counts every vote against the nearest label. The latter measures how many more votes the most popular single class gets.

   Suppose the nearest labeled image is a cat. The 13 neighbors predict 8 dogs, 3 cats and 2 ducks. Disagreement is $13-3=10$. The gap is $8-3=5$. A second target has 5 dogs, 3 cats and 5 ducks. It also gives 10 disagreement votes, but only 2 gap votes. The gap favors a clear alternative.

5. For the original coverage mask, define $B_i=\{j:\lVert x_i-x_j\rVert_2<r\}$. The radius is 0.65 on CIFAR-100 and 0.85 on ImageNet50. Set $O_j(S)=1$ if no center in $S$ covers $j$, and 0 otherwise. Repeat this choice 100 times, adding each winner to $Q$ immediately.

$$i^*=\arg\max_{i\notin L\cup Q}\sum_{j\in B_i} O_j(L\cup Q)\,\omega_j.$$

   If all remaining scores are zero, revert to plain coverage. Resolve ties in pool order. A new ball with two votes of 10 and 8 beats one with three votes of 2. Plain ProbCover picks the ball with three images.

6. Reveal the 100 new labels, update $L$, empty $Q$, and evaluate on the clean test set. Use all labeled examples for cosine 1NN and the original MLP. Repeat until 2,000 labels. The scorecard counts only measured, paired budgets. One fixed synthetic draw is shared by all methods. CIFAR-100N uses a separate fixed human label vector.

### Ingredients for the ablations

**Raw** uses $z=x$. **Local** changes only the vectors used by the prototypes. For the 13-neighbor residual $d_i=x_i-\frac1{13}\sum_{t\in N_{13}(i)}x_t$, compute $C=\mathrm{Cov}(d_i)$ over the eligible training images. Use $z_i=\mathrm{unit}(C^{-1/4}(x_i-\bar x))$ with the same numerical treatment as the local classifier. The acquisition balls and 1NN evaluation always use $x$.

Write $E_j=\mathbf1[p_j\ne a_j]$, $A_j(f)=\sum_{t\in B_j}O_t(L)f_t$, $n_c$ for the number of labeled examples of class $c$, and $M_c$ for the number of pool images predicted as $c$. Let $g_j$ be the gap between the two highest prototype scores and $\bar g$ its pool mean.

| Weight | Target vote | Reason |
|---|---|---|
| Neighbor disagreement | $13-v_j(a_j)$ | Find neighborhoods poorly served by their nearest label. |
| Raw prototype gap / Local prototype gap | $D_j$ | Ask for a coherent rival class. |
| Local gap + base vote | $13+D_j$ | Keep every uncovered target in play. |
| Direct disagreement | $E_j$ | Test whether one prediction suffices. |
| Direct disagreement + base vote / Direct agreement + base vote | $1+E_j$ / $2-E_j$ | Test the strength and direction of disagreement. |
| Ball disagreement / Ball disagreement + base vote | $A_j(E)$ / $A_j(1+E)$ | Pool errors inside the radius. |
| Ball of local gaps | $A_j(D)$ | Pool local gaps inside the radius. |
| Neighbor consensus | $V_j$ | Favor places with one popular prediction. |
| Majority disagreement | $1+E_j\max(0,2V_j-13)$ | Reward disagreements backed by a majority. |
| Neighbors’ own disagreements | $1+\sum_{t\in N_{13}(j)}E_t$ | Use each neighbor’s own nearest label. |
| Inverse class count / Local inverse class count | $1/n_{p_j}$ | Favor classes with fewer labels. |
| Inverse square root of class count | $1/\sqrt{n_{p_j}}$ | Soften the previous adjustment. |
| Inverse nearest class count | $1/n_{a_j}$ | Choose the class using the nearest label. |
| Predicted to labeled class ratio | $M_{p_j}/n_{p_j}$ | Compare apparent demand to labeled supply. |
| Prototype margin / Local prototype margin | $\exp(-g_j/\bar g)$ | Target uncertain class boundaries. |
| Prototype score difference / Local prototype score difference | $\max_c s_{jc}-s_{j,a_j}$ | Use continuous scores in place of votes. |

Continuous weights are scaled and rounded to integers before selection. The radius on ImageNet50 came from an exploratory clean-test sweep. These are pilot comparisons on one draw. NPC is an external reference with its own AUM mask, while ProbCover is the matched parent.

### Testing the same signals in MaxHerding

The three MaxHerding trials retain the original full pool, $h=1$ and the parent's first 100 labels. For $S=L\cup Q$, $K_{ij}=\exp(-\lVert x_i-x_j\rVert^2)$, choose

$$i^*=\arg\max_{i\notin S}\sum_j\omega_j\max(0,K_{ij}-\max_{s\in S}K_{sj}).$$

| Weight | $\omega_j$ | Purpose |
|---|---|---|
| MaxHerding · neighbor disagreement | $13-v_j(a_j)$ | Test the same 13 votes under continuous coverage. |
| MaxHerding · local gap | $D_j$ in local features | Reward a strong local alternative. |
| MaxHerding · uncovered or disputed | $\max(O_j(L),E_j)$ | Limit attention to targets outside the balls or in dispute. |

Only the last of these weights uses a radius. Every candidate still needs positive Gaussian improvement to earn credit. All 100 selections in a batch use the same target weights.

### Limiting repeated coverage

Write $n_j$ for the number of labeled centers whose balls already contain $j$. Let $d_j=13-v_j(a_j)$ and $O_j=\mathbf1[n_j=0]$. Excessive sampling of the same region may reduce diversity for the MLP. We therefore test how strongly to reopen it. These rules use $R_j$ in the first equation. Labeled images receive zero. A selection in the current batch still covers its ball immediately.

| Rule | $R_j$ |
|---|---|
| Disagreement · one revisit | $d_j\mathbf1[n_j\le 1]$ |
| Disagreement · diminishing votes | $d_j/(1+n_j)$ |
| Direct · one revisit | $O_j+E_j\mathbf1[n_j=1]$ |
| Direct · diminishing votes | $O_j+(1-O_j)E_j/(1+n_j)$ |
| Direct · quarter vote / Direct · tenth vote | $O_j+(1-O_j)E_j/k$ with $k=4$ or $10$ |
| Neighbor vote · one revisit | $13O_j+d_j\mathbf1[n_j=1]$ |

**Why the denominator?** Give a target diminishing credit each time another labeled image represents it. After $n$ representatives the harmonic total is $H_n=1+1/2+\cdots+1/n$ with $H_0=0$. One extra representative adds $H_{n+1}-H_n=1/(1+n)$. Multiplying by the target’s disagreement gives $d_j/(1+n_j)$. We freeze this weight at the start of a batch and let a target vote at most once within that batch. For 10 disputed votes and 3 prior representatives this gives 2.5 votes. With no prior representative it gives 10.

**What the scorecard separates.** The original noise draw is exploratory. The two repeat draws compare all references through 1,400 labels. The diminishing variants reused those draws after the first study. The last table tests the fixed diminishing disagreement rule on three new noise draws, using the two label-independent controls through 2,000 labels. The MLP checks use separate paired training runs. The optional label filtering check changes only which already-labeled images reach 1NN. Those filtered scores never enter the acquisition curves.
