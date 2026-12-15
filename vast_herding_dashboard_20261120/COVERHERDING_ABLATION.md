### Closer only · disagreement

A closer image can change a nearest-neighbor prediction. A farther image cannot. **The first 100 images are identical to ProbCover.** After that we change two things.

1. **Give a target more votes when nearby predictions disagree with its nearest observed label.** Compute one normalized class mean per observed class. Predict the class of each training image by its nearest mean. Count how many of the target’s 13 nearest other images predict a class different from that nearest label. Call the count $d_j$.
2. **Count those votes only for candidates closer than the nearest labeled image.** Keep the original radius. In each batch greedily select the candidate with the most remaining votes, then remove exactly the votes it received. If all remaining scores are zero, give each remaining eligible target one vote. After 100 selections, reveal their labels and recompute. Train or evaluate on all labeled images.

For example, a target’s nearest labeled image is a cat at distance 0.40. Ten neighbors predict dog and three predict cat. Its vote is 10. At radius 0.65, a candidate at 0.55 gets zero and one at 0.32 gets 10. We never see either candidate’s label while making this choice.

The detailed steps and formula below start with the original ball. The section **Which image can become the new nearest neighbor?** gives the precise eligibility test.

### Other ways to revisit a region

**Disagreement · diminishing votes** discounts **All-target disagreement** each time a labeled image covers the target. **Reopen on direct disagreement** gives a disputed target one vote. These are separate ablations.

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

**What the scorecard separates.** The original noise draw is exploratory. The two repeat draws compare all references through 1,400 labels. The diminishing variants reused those draws after the first study. Five fresh draws test the fixed closer-only disagreement rule. Three earlier draws test diminishing disagreement separately. Each comparison shows which controls have finished. The MLP checks use separate paired training runs. The optional label filtering check changes only which already-labeled images reach 1NN. Those filtered scores never enter the acquisition curves.

### Which image can become the new nearest neighbor?

An old target can still vote even when a candidate is farther away than the current nearest labeled image. **Closer only** changes that one edge test. Use the same first 100 images, radius and labels. At the start of each batch, keep candidate $i$ eligible for target $j$ only if

$$\|x_i-x_j\|<\min\left(\delta,\min_{\ell\in L}\|x_\ell-x_j\|\right).$$

Greedily maximize the sum of target votes on these edges. After selecting $i$, remove its newly represented targets for the rest of this batch. A tie with an older image leaves the older image first. For example, if the radius is 0.65 and the old nearest label is at 0.40, a center at 0.55 gets no credit. A center at 0.32 can receive the vote. The new image may still have the same class or a noisy label.

| Variant | Vote before the closer-image test |
|---|---|
| Closer only · unit | $1$ |
| Closer only · disagreement | $d_j$ |
| Closer only · diminishing votes | $d_j/(1+n_j)$ |
| Closer only · direct | $\max(O_j,E_j)$ |

The **CIFAR-100N · all references** view compares the third rule with the four acquisition methods and both U-Herding implementations. It uses the official human labels with the same clean test targets. All classifiers receive exactly the labels selected by each method, with NPC’s AUM mask applied only to NPC. The CPU MLP is retrained separately for each selection.

### How much weight goes to each predicted class?

Let $w_j=d_j/(1+n_j)$ for an unlabeled target and 0 for a labeled one. Let $p_j$ be its nearest prototype’s class, $M_c$ the number of eligible training images predicted as $c$, $m_c$ the number of labeled images predicted as $c$, and $W_c=\sum_{j:p_j=c} w_j$. These are four separate changes to the original diminishing votes.

| Variant | Vote | What it tests |
|---|---|---|
| Diminishing votes · class count | $w_j/(1+m_{p_j})$ | Reduce repeated sampling of represented classes. |
| Diminishing votes · class share | $w_j M_{p_j}/W_{p_j}$, or 0 for zero mass | Keep each predicted class’s total vote proportional to its size. |
| Diminishing votes · plus coverage | $w_j+13O_j$ | Reward discovery as well as disagreement. |
| Diminishing votes · direct conflict | $w_j E_j$ | Require a direct disagreement. |

### Is the nearest labeled image disputed?

Let $s(j)$ index the labeled image closest to $j$. Compute $e_j=13-v_{s(j)}(a_j)$ using the 13 peers of that labeled image. This tests whether its local neighborhood disputes the observed label. The data available to the selector are identical to the earlier variants.

| Variant | Vote for an unlabeled target |
|---|---|
| Nearest label · reopen | $13O_j+(1-O_j)e_j$ |
| Nearest label · diminishing votes | $e_j/(1+n_j)$ |
| Nearest label · joint disagreement | $e_j d_j/(1+n_j)$ |
| Nearest label · joint reopening | $169O_j+(1-O_j)e_j d_j$ |

### How well does a ball represent a neighborhood?

Define $A_{ij}=\mathbf1[\|x_i-x_j\|<\delta]$ and $H_{jt}=\mathbf1[t\in N_{13}(j)\cup\{j\}]$. Then $Q=AH^\top$ counts how many of the 14 images around $j$ fall inside $i$’s ball. For example, $Q_{ij}=9$ means that a uniformly chosen member of this neighborhood has probability $9/14$ of being covered by $i$. These acquisitions use features alone. They reuse the selected order across all annotation conditions.

Three variants change only the target vote. The standard ProbCover mask still removes all covered targets. Weights are fixed within a batch.

| Variant | Vote |
|---|---|
| Neighborhood · residual | $14-\max_{\ell\in L}Q_{\ell j}$ |
| Neighborhood · uncovered peers | $(HO)_j$ |
| Neighborhood · reverse peers | $(H^\top O)_j$ |

Seven controls change the similarity function. Use unit votes in the MaxHerding formula, replace the kernel $K$ as shown, and update the best similarity after every choice. The first 100 images remain identical to ProbCover. Write $R(M)$ for dividing each row by its sum and $C(M)$ for dividing each column by its sum. All neighborhoods contain the center.

| Variant | Similarity $K$ |
|---|---|
| Neighborhood · soft coverage | $Q$ |
| Neighborhood · inside ball | $A_{ij}Q_{ij}$ for each pair |
| Neighborhood · mean coverage | $14A+Q$ |
| Neighborhood · outward votes | $AH$ |
| Neighborhood · equal votes | $A R(H^\top)$ |
| Neighborhood · balanced votes | Start with $P=H^\top$. Repeat $P=C(R(P))$ 12 times. Use $A R(P)$. |
| Neighborhood · ball walk | $A R(A)$ |

### Netta’s NPC with rejected centers

1. Use [the published NPC selector](https://github.com/nettashafir/active_learning_with_label_noise/blob/733651bb0943a96392895103eb2ffc4e99a7c7d1/deep-al/pycls/al/npc.py) and its original AUM. Start from zero, leave the first 100 images unchanged, and use the same noisy annotation for each image across both arms.
2. At each stock selection group, let $G$ be the labeled centers retained by AUM and $F$ the currently rejected ones. Remove targets already covered by $G$. Neither arm can query any labeled image again.
3. **Only this vote changes.** For each remaining target let $r_j=\sum_{i\in F} A_{ij}$. NPC gives one vote. The variant gives $1/(1+r_j)$, rounded to six decimal places. If two rejected centers previously covered the target, its vote falls to $1/3$.
4. Sum the votes inside each candidate’s ball. Pick the highest total with the release’s random tie rule. Remove all targets that choice newly covers. Repeat until the current group is full. Keep the original group sizes of 100 on CIFAR-100 and 50 on ImageNet50. The released procedure refits AUM and returns 100 selections per round.
5. Train the original 500-epoch linear classifier on the AUM-retained labels. Evaluate 1NN separately on that same set. The main radius is the original 0.65. The ImageNet50 sensitivity check uses 0.85 for both arms.

**Why this vote?** As a model, give the chance of keeping a label in a region a Beta$(1/2,1/2)$ prior. With zero retained centers and $r$ rejected centers, the predicted chance of retaining one more is $1/[2(1+r)]$. Multiplying every vote by two leaves the greedy ranking unchanged. This model is an approximation because AUM can change earlier masks.

### Would a nearby candidate also cover this target?

Keep the ProbCover first 100 images, radius, labels and evaluation. Let $A_{ij}$ equal one if candidate $i$ covers target $j$. Take $H$ to be the indicator of an image and its 13 nearest other training images. Compute $M=HA$ and $Q=AH^\top$.

* $M_{ij}$ counts how many of the 14 images around the **candidate** cover the target.
* $Q_{ij}$ counts how many of the 14 images around the **target** the candidate covers.

If 11 nearby candidates cover a target and this candidate covers 7 of the target’s neighbors, the two counts are 11 and 7. The sum gives 18 and the product gives 77. Dividing by 28 or 196 turns those scores into probabilities without changing the selection.

| Variant | Similarity $K_{ij}$ | Weight $\omega_j$ |
|---|---|---|
| Stability · candidate | $M_{ij}$ | $1$ |
| Stability · candidate inside ball | $A_{ij}M_{ij}$ | $1$ |
| Stability · either side | $M_{ij}+Q_{ij}$ | $1$ |
| Stability · both sides | $M_{ij}Q_{ij}$ | $1$ |
| Stability · dense targets | $A_{ij}$ | $M_{jj}$ |
| Stability · isolated targets | $A_{ij}$ | $15-M_{jj}$ |

Use the same greedy MaxHerding formula for each row. The last two are weighted ProbCover because the original binary ball is used. After picking a candidate, update the best similarity to each target immediately. These six variants use no observed labels to select images.

### Does a target have a convincing alternative class?

Keep the same closer-image test. Change only the vote. Let $v_c$ count the 13 neighbors predicting class $c$, and let $a$ be the nearest observed label. Write $[x]_+=\max(0,x)$.

| Variant | Target vote |
|---|---|
| Closer only · disagreement | $13-v_a$ |
| Closer only · expected agreement | $[\sum_c v_c^2-13v_a]_+$ |
| Closer only · distinct peers | $[\sum_c v_c(v_c-1)-12v_a]_+$ |
| Closer only · majority gap | $\max_c v_c-v_a$ |

For expected agreement, imagine drawing two neighbors independently. Their probability of predicting the same class is $\sum_c(v_c/13)^2$. The probability of agreement with the old label is $v_a/13$. Take the positive improvement and multiply by 169 to get the integer vote. Distinct peers use different neighbors for the two draws. Majority gap uses the most common prediction. These are proxies for agreement. An actual new annotation can still be wrong.
