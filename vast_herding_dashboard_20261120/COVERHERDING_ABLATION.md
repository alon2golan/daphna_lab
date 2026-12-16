### Shared votes + discount

**Goal.** Choose a new label that represents many similar images. When several labeled images already represent the same part of the pool, give that part a smaller vote. This changes the selected images. All selected annotations stay in the classifier.

**Start from ProbCover.** Normalize the training features $x_i$. Start with an empty selected set $S$. The training pool contains $N$ images. The ordinary ball matrix is $A_{it}=\mathbf1[\|x_i-x_t\|_2<r]$, including the center itself. In all the variants, use the same greedy gain

$$G_i=\sum_{j=1}^N \omega_j[K_{ij}-b_j]_+,\qquad b_j=\max_{s\in S} K_{sj},\qquad [v]_+=\max(0,v).$$

Start $b_j$ at zero. ProbCover uses $K=A$ and $\omega=1$, so this counts newly covered images. MaxHerding uses $K_{ij}=\exp(-\|x_i-x_j\|_2^2)$ and $\omega=1$. The full rule changes two components relative to ProbCover, the credit $K$ and weight $\omega$. Compared with **Shared votes · unit weight**, only $\omega$ changes.

**1. Share credit inside each ball.** For each target $j$, find $N_j$ containing itself and its 13 nearest other training images. The list may extend beyond the ball. Each image $t$ divides one vote equally among targets listing it.

$$d_t=\sum_j\mathbf1[t\in N_j],\qquad P_{tj}=\mathbf1[t\in N_j]/d_t.$$

**2. Estimate agreement.** Build a directed graph $H$ connecting each training image to its 13 nearest other training images. Set $W=H+H^\top$ and $Q=\operatorname{diag}(W\mathbf1)$. Take the top $C$ eigenvectors of $Q^{-1/2}WQ^{-1/2}$, with $C=100$ on CIFAR and $C=50$ on ImageNet50. Normalize row $i$ to unit length to obtain $z_i$. Close directions suggest similar neighborhoods. No class labels are used in this calculation.

**3. Change the credit.** If image $i$ covers $t$, give it more credit when their graph directions agree. Add the shares received by each target.

$$K_{ij}=\sum_t A_{it}[z_i^\top z_t]_+P_{tj}.$$

The simpler variant **Shared votes without agreement** uses $K=AP$. It still uses $z$ in the scalar discount.

**4. Change the target weight once per batch.** Let $L$ contain only the labeled images from completed batches. The main rule counts how strongly they already represent $j$.

$$m_j=\sum_{\ell\in L}(z_j^\top z_\ell)^2,\qquad \boxed{\omega_j=\frac{1}{1+m_j}}.$$

For example, if two earlier labels have similarities $1$ and $0.5$ to $j$, then $m_j=1.25$ and $\omega_j=1/2.25=0.444$. If two candidates give new credit to separate targets, one gaining $1$ at this target and the other gaining $0.7$ at an unrepresented target, unit weights pick the first. With the discount, $0.444<0.7$, so the second wins.

**5. Select and evaluate.** Repeat 100 times per batch. Pick the available $i$ with highest $G_i$, break ties by training-pool order, add it to $S$ and update $b_j\leftarrow\max(b_j,K_{ij})$ immediately. After 100 choices, get their labels, update $L$, and repeat to 2,000. The first batch of each weighted rule equals its own unit-weight parent. The shared affinities and weights are rounded to five decimals. This scalar rule uses only training features during selection. Evaluate on the original clean test set with cosine 1NN and, where marked, the same 300-epoch MLP. Every human-label comparison uses the fixed CIFAR-100N vector separately.

### Support normalization

**Question.** Should a selected image that resembles thousands of others reduce thousands of votes at full strength? The support-count experiments keep the same images eligible and change only how support is counted. A larger count gives a target less influence on the next choice.

1. **Build the shared kernel.** Start from steps 1–3 above. Use the mean of the three ProbCover ball indicators for $A$. On CIFAR use radii $0.600,0.625,0.650$, and on ImageNet50 use $0.825,0.850,0.875$. Let $N$ be the number of eligible training images, $C$ the class count, and $H=N/C$ the average class size. Keep the same unit graph directions $z_j$.
2. **Measure how far each image reaches.** Set $q_{sj}=(z_s^\top z_j)^2$ and $e_s=\sum_j q_{sj}/H$. An image with $e_s=4$ contributes four times as much total support as an average class contains images. Compute each $e_s=z_s^\top(Z^\top Z)z_s/H$ using a $C$ by $C$ matrix. There is no need to store all $N^2$ overlaps.
3. **Choose one rule.** The table gives $r_{sj}$, the amount added to target $j$ after choosing image $s$. For Effective dimension, compute $\rho=1/\operatorname{mean}_s e_s$ once. Equivalently, for the eigenvalues $\lambda_k$ of $Z^\top Z$, $\rho=(\sum_k\lambda_k)^2/(C\sum_k\lambda_k^2)$. It approaches one when all graph directions have similar strength and shrinks when a few directions dominate.

| Rule | Contribution $r_{sj}$ | Why |
|---|---|---|
| Immediate discount | $q_{sj}$ | Count all overlapping directions. This is the matched parent. |
| Relative occupancy | $q_{sj}/e_j$ | Give each target the same total potential support from the pool. |
| Equal source | $q_{sj}/e_s$ | Every selection adds exactly $H$ support across the entire pool. |
| Balanced overlap | $w_s q_{sj}w_j$ | Equalize both row and column totals at $H$. Start $w=1$ and repeat $w_s\leftarrow w_s\sqrt{H/(w_s\sum_j q_{sj}w_j)}$ until all relative errors are below $10^{-9}$. |
| Projected source | $H P_{sj}^2/P_{ss}$ | Correct for correlated graph directions. For $P=Z(Z^\top Z)^{-1}Z^\top$, $P^2=P$ gives $\sum_j P_{sj}^2=P_{ss}$. |
| **Effective dimension** | $q_{sj}(1-\rho+\rho/e_s)$ | Apply part of the Equal source correction based on the graph itself. |
| Boost narrow | $q_{sj}\max(1,1/e_s)$ | Increase contributions only from images with small reach. |
| Reduce broad | $q_{sj}\min(1,1/e_s)$ | Decrease contributions only from images with large reach. |
| Fixed midpoint | $q_{sj}(1+1/e_s)/2$ | Average the two counts, giving 50% to each. |
| Geometric midpoint | $q_{sj}/\sqrt{e_s}$ | Take the geometric mean of the two counts. |
| Harmonic midpoint | $2q_{sj}/(1+e_s)$ | Average the denominators. The multiplier can never exceed two. |

4. **Choose images.** Start with $m_j=b_j=0$. Pick the remaining image with the largest gain, breaking ties by pool order.

$$\omega_j=\frac{1}{1+m_j},\qquad G_i=\sum_j\omega_j[K_{ij}-b_j]_+.$$

5. **Update immediately.** If $s$ wins, set $m_j\leftarrow m_j+r_{sj}$ and $b_j\leftarrow\max(b_j,K_{sj})$ for every target, including within the current batch. Obtain all labels after each 100 selections and keep every one. Only training features determine the order. Score the same order under each clean or noisy annotation vector. The two validation winners, Equal source and Effective dimension, also have separate MLP results on the three primary banks.
6. **Check robustness.** In Disjoint halves, rebuild everything inside each half of the training pool and evaluate on the same clean test images. The seven-radius comparison gives ProbCover the best of seven radii at each budget.
7. **Test the weight on its own.** In Direct transfers keep the original ProbCover ball indicator or MaxHerding Gaussian as $K$. Start from that method’s first 100 selections. Count all 100 in $m_j$, then continue with the same kernel. Compare unit weights, Immediate discount and Effective dimension. Every method keeps its own first batch and the same classifier. The first checkpoint is always a tie with its parent.
8. **Vary the pool.** For 80% subsets, draw 80% of the training images without replacement and rebuild the graph. Repeat five times with seeds 101 to 105. The subsets overlap. Compare to the better of two ProbCover radii and unit-weight coverage by the three balls before vote sharing. Take the maximum within each subset and budget before averaging over subsets. No U-Herding or MaxHerding results are inferred for these subsets.

**Example.** Let $e_s=4$, $q_{sj}=0.8$ and $\rho=0.5$. Immediate discount adds $0.8$, Equal source adds $0.2$ and Effective dimension adds $0.5$. Starting from zero these give the target weights $0.56$, $0.83$ and $0.67$ respectively. The same candidate can therefore win under one rule and lose under another.

#### Two views

**Question.** If two images look alike in the graph but different in their original features, how much should labeling one reduce the importance of the other?

1. Use the same three-ball shared-vote kernel $K$ as Immediate discount. Let $z_i$ be a unit graph vector and $x_i$ the original unit image feature. Start with an empty selected set $S$.
2. Use $f_i=\mathrm{unit}(x_i-\bar x)$ for the first three rows below. In the last two rows use the transformed feature defined below. All means and matrices use only eligible training images.
3. For each target $j$ and selected image $s$, compute $a_s=z_s^\top z_j$ and $b_s=f_s^\top f_j$. Write $A=\sum_{s\in S}a_s^2$ and $B=\sum_{s\in S}b_s^2$. Pick one row for the whole run.

| Method | Target weight $\omega_j$ | What changes |
|---|---|---|
| Fixed 50/50 mix | $1/(1+(A+B)/2)$ | Average the two amounts of support. This is the control. |
| Joint cosine | $1/(1+\sum_{s\in S}((a_s+b_s)/2)^2)$ | Average the two cosines before squaring. Disagreement makes each selected image count less. |
| Separate discounts | $\frac12(1/(1+A)+1/(1+B))$ | Average the final weights so the less represented view has more influence. |
| Local covariance | Same as Fixed 50/50 mix | Use differences from 13 neighbors to estimate which feature directions vary locally. |
| Global covariance | Same as Fixed 50/50 mix | Use variability across the entire pool instead. |
| Graph correction | $1/(1+\sum_s(h_s a_s^2+b_s^2)/2)$ | Count a broad neighborhood less in the graph. |
| Both corrections | $1/(1+\sum_s h_s(a_s^2+b_s^2)/2)$ | Apply the same correction to both cosines. |

4. For Local covariance let $d_i=x_i-\frac1{13}\sum_{t\in N_{13}(i)}x_t$ with $i$ excluded. For Global covariance let $d_i=x_i$. Compute $D=\frac1N\sum_i(d_i-\bar d)(d_i-\bar d)^\top$ once and use $f_i=\mathrm{unit}(D^{-1/4}(x_i-\bar x))$ in step 2. Floor the eigenvalues at one millionth of their mean. The classifier still uses the original features.
5. The two correction rules keep the original centered features. Let $e_s=(C/N)\sum_i(z_s^\top z_i)^2$ where $C$ is the number of classes. Set $\rho=1/\mathrm{mean}_s(e_s)$ over the entire pool and $h_s=1-\rho+\rho/e_s$ as in Effective dimension. For instance, $e_s=2$ and $\rho=0.5$ give $h_s=0.75$.
6. Pick the unselected $i$ maximizing $\sum_j\omega_j[K_{ij}-\max_{s\in S}K_{sj}]_+$, with empty maxima set to zero. Add $i$ to $S$ and repeat from step 3, including pending selections. Labels play no part in the order.

**Example.** For two selected images suppose the graph cosines are $(1,0)$ and feature cosines are $(0,1)$. Both support totals are 1. Fixed 50/50 and Separate discounts give $1/2$. Joint cosine counts two contributions of $1/4$ and gives $2/3$. If the covariance transform changes the two feature cosines to $(0,0.5)$, its weight is $1/(1+(1+0.25)/2)\approx0.615$.

#### Feature split

**Motivation.** The graph and the image features might tell us the same thing. Keep the graph part of Fixed 50/50 mix and change only which visual information the second part counts.

1. Put the centered unit features in the rows of $F$ and the graph directions in the rows of $Z$. Use only the eligible training images. Find a matrix $Q$ whose columns form an orthonormal basis for the columns of $Z$.
2. Compute $P=Q(Q^\top F)$, the least-squares prediction of the visual features from the graph. Compute the remaining detail $R=F-P$. The residual satisfies $Z^\top R=0$.
3. **Choose the visual vector** $v_j$ from one row. Fixed 50/50 mix uses $F_j$, Graph prediction uses $\mathrm{unit}(P_j)$, and Residual detail uses $\mathrm{unit}(R_j)$.
4. Use the same three-ball gain and update $\omega_j=1/(1+\tfrac12\sum_{s\in S}[(z_s^\top z_j)^2+(v_s^\top v_j)^2])$ after every choice. Ask for labels after each batch of 100. Evaluate on the original features.

**Example.** Suppose the graph identifies two groups perfectly. Then $P_j$ is the mean feature of the group containing $j$. Two images with features $(0.8,0.6)$ and $(0.8,-0.6)$ in one group have prediction $(0.8,0)$ and residuals $(0,0.6)$ and $(0,-0.6)$. Both variants count this pair as similar because the cosine is squared. The original squared visual cosine is only $0.28^2$. This illustrates a limitation of counting opposite directions as similar.

#### Weight only

**Question.** Would the same weight help if we kept the original selector and its starting batch?

1. Choose a kernel $K$ once. ProbCover uses its binary ball. MaxHerding uses the full Gaussian with $h=1$. Shared votes uses the three-ball agreement score above. Copy the first 100 selections from that kernel with unit weights.
2. Set $a_j=\max_{s\in S}K_{sj}$ for the current selection $S$. Use $\omega_j=1$ for the control. For the other two arms use step 4 of Feature split with $v_j=F_j$ or $v_j=\mathrm{unit}(P_j)$.
3. Select $i^*=\arg\max_{i\notin S}\sum_j \omega_j\max(0,K_{ij}-a_j)$. Immediately add that image to $S$ and update both $a$ and $\omega$. Repeat to 2,000 labels. Evaluate all labeled images by cosine 1NN every 100.
4. Compare to each kernel's own unit control. For Shared votes, also compare to the earlier runs that turned on the weight from the first selection. This last difference includes the effect of that first batch on later selections.

#### Target priors

**What changed?** The selector decides how much an image can help each target. The new multiplier changes how much the target matters. For example, a target could have neighbors that almost always agree.

**A. Keep the selector and change one multiplier**

1. Start with the same training features and eligible images as the baseline. For ProbCover use the binary ball $K_{ij}=\mathbf 1[\lVert x_i-x_j\rVert\le r]$ and $\omega_j^0=1$. The fixed radii are 0.600 for CIFAR-100 BYOL, 0.650 for SimCLR and Barlow Twins, 0.625 for MoCo and 0.825 for ImageNet50 BYOL. For MaxHerding keep its Gaussian kernel with $h=1$ and $\omega_j^0=1$. MaxHerding and **ProbCover · first 100 fixed** start with their respective first 100 selections. Ordinary ProbCover starts empty.
2. For **Fixed 50/50 mix** start empty. Use the three-ball shared kernel from Support normalization and the two unit vectors $z_j,f_j$ from Two views. After every choice, recompute $\omega_j^0=1/(1+\sum_{s\in S}[(z_s^\top z_j)^2+(f_s^\top f_j)^2]/2)$. The selected set $S$ includes pending selections, whose labels are unknown.
3. Pick one multiplier $a_j$ below. The baseline always uses $a_j=1$.
4. Set $\omega_j=a_j\omega_j^0$. For each unselected candidate $i$, compute $G_i=\sum_j\omega_j[K_{ij}-\max_{s\in S}K_{sj}]_+$ with a zero maximum for an empty set. Add the candidate of largest gain to $S$ and update the maxima immediately. Ties use pool order. Obtain labels after each 100 selections and continue to 2,000. All weights use only training geometry.

| Weight | Multiplier | Motivation |
|---|---|---|
| More agreement | $1+q_j$ | One label could represent two similar neighbors. |
| More variety | $2-q_j$ | Different neighboring classes may each need a label. |
| Path ratio | $t_j/d_j$ | Give more weight to targets connected indirectly to many images. |
| Inverse path ratio | $d_j/t_j$ | Give less weight to targets already reachable through indirect paths. |

**Compute agreement.** Take the 13 nearest *other* images of $j$. For each of the 78 unordered pairs $(s,t)$, square the dot product of their unit graph vectors. Average to obtain $q_j$. With ideal class indicator vectors, $q_j$ is the probability of a same-class pair. The learned graph vectors only approximate that event. At $q_j=0.8$, the first two multipliers are 1.8 and 1.2. A base weight of 0.5 becomes 0.9 or 0.6.

**Compute path reach.** Count the images in the ordinary ball including the target itself to get $d_j$. Join images within the fixed radius $r$ by edges costing $(\lVert x_i-x_j\rVert/r)^3$. Count all images reachable at total cost at most one, including the target, to get $t_j$. For four direct and six reachable images the multipliers are 1.5 and 0.667. The two **Path coverage** controls instead use this reachable set as the coverage ball with unit weights, either including or excluding each center itself.

**B. Disagreement · noisy labels**

1. Start with the first 100 images selected by ordinary ProbCover. **Mix start** replaces just this first batch with the first 100 from Fixed 50/50 mix. Receive the 100 labels.
2. For each observed class $c$, normalize the sum of its labeled feature vectors to obtain $\mu_c$. Assign each training image $t$ a provisional class $p_t=\arg\max_c x_t^\top\mu_c$. No test images or hidden training labels enter these estimates.
3. For each unlabeled target $j$, find its closest labeled image $s$. Count the 13 neighbors whose predictions disagree with the observed label of $s$, giving $D_j=\sum_{t\in N_{13}(j)}\mathbf1[p_t\ne\tilde y_s]$. These neighbors exclude $j$.
4. Count all $d_j$ images in the original fixed ball. Count the $m_j$ that are strictly closer to $j$ than $s$ is. Only these images can claim $j$ this batch. Keep the following weights fixed until the batch is labeled.

| Rule | $\omega_j$ | Example with $D_j=8$, $m_j=2$, $d_j=4$ |
|---|---|---|
| Disagreement | $D_j$ | 8 |
| Available fraction | $D_j m_j/d_j$ | 4 |
| Equal contribution | $D_j d_j/m_j$ if $m_j>0$, otherwise 0 | 16 |

5. Choose the available image with the largest sum of weights over targets it can claim. Remove each claimed target from this batch. When every score is zero, count eligible targets equally. After 100 choices, reveal their labels, allow targets to vote again and return to step 2. A previously labeled image is never selected again. Ordinary ProbCover uses unit weights and leaves covered targets out permanently.
6. Evaluate with cosine 1NN using all labeled examples on the original clean test labels. The marked comparisons also have matched MLP results. Report fixed human annotations separately from synthetic noise.

#### Replacement chances

**Question.** When several images could help a target, how much should that target affect the next choice? Choose one selector to compare rules with the same starting images. Each rule acquires a new batch of 100 before seeing its labels. All evaluation methods use the selected labels unchanged.

**A. ProbCover start or Fixed mix start**

1. Use Target priors part B, steps 1–4. For a target $j$, let $D_j$ count disagreeing neighbors, $d_j$ count all images inside its ball and $m_j$ count the ones closer than the nearest labeled image. An uncovered target has $m_j=d_j$.
2. **Change the weight only.** Available fraction uses the chance that one uniformly chosen ball member is closer. Two chances uses the chance that *both* of two distinct members are closer. This favors targets with several possible replacements. The probabilities are computed directly.

| Weight | Formula | $D=8$, $m=2$, $d=4$ |
|---|---|---|
| Disagreement | $D$ | 8 |
| Available fraction | $D m/d$ | 4 |
| Two chances | $D m(m-1)/(d(d-1))$ | $8/6$ |
| Uncovered only | $D\,\mathbf1[m=d]$ | 0 |

3. For an uncovered target, including a singleton, all four give $D$. Use step 5 of part B. **Uncovered only** permanently drops covered targets even when all scores vanish. This gives the ordinary ProbCover rule with disagreement weights. A two-chance score still selects one image at a time.
4. The MLP check covers 400, 800 and 1,400 labels under 20% and 50% symmetric noise and separately CIFAR-100N. The other conditions have 1NN curves.

**B. MaxHerding**

1. Keep the full Gaussian kernel and the first 100 MaxHerding images. Given the selected set $S$, write $b_j=\max_{s\in S} K_{sj}$. The remaining improvement from candidate $i$ is $\Delta_{ij}=[K_{ij}-b_j]_+$. At each batch boundary compute $A_j=\sum_{i\notin S}\Delta_{ij}$.
2. **Change the target weight.** MaxHerding uses 1. Disagreement uses $D_j$. Relative votes uses $D_j/(1-b_j)$. The three new weights use $\omega_j=T_j/A_j$. Use zero when the denominator vanishes.

| Weight | Total $T_j$ | Why |
|---|---|---|
| Ball share | $d_j\mathbf1[m_j=d_j]$ | Give uncovered images their total ProbCover vote. |
| Closer share | $m_j$ | Let covered images with closer options still contribute. |
| Disputed share | $D_j m_j$ | Prioritize possible corrections of disputed labels. |

3. Pick the available image maximizing $\sum_j \omega_j\Delta_{ij}$. Update $b_j$ and the gains after each choice. Keep weights fixed for 100 choices, obtain labels, then return to step 1. At the start of a batch, a target with $A_j>0$ contributes exactly $T_j$ across all candidates. For example, if two candidates offer 0.3 and 0.1 and the target has $m_j=2$, Closer share gives weight $2/0.4=5$ and contributions 1.5 and 0.5.

**C. Consensus margin**

1. Follow Calibrated margin below. Keep the three-ball kernel, graph vectors $z$, classifier, calibration and first 100 images fixed. Compute $u_j=1-(p_1-p_2)\mathbf1[c_1=a_j]$. If the classifier disagrees with the nearest labeled image, $u_j=1$.
2. **Change only the numerator** of $\omega_j=f(u_j)/(1+\sum_{s\in S}(z_s^\top z_j)^2)$. Freeze $f$ for 100 choices. Update the denominator and the best kernel value after every choice. Maximize the same weighted gain as in B.

| Weight | $f(u)$ | At $u=0.4$ |
|---|---|---|
| Consensus margin | $u$ | 0.40 |
| Both thresholds | $u^2$ | 0.16 |
| Either threshold | $1-(1-u)^2$ | 0.64 |

3. Imagine two independent thresholds uniform between 0 and 1. The last two formulas give the chance that $u$ exceeds both or at least one. The former suppresses intermediate uncertainty and the latter boosts it. Use the formula directly. Choose one variant for MLP by its worst mean gain over Consensus margin on the three clean training validation sets. Use this choice everywhere, including CIFAR-100N.

#### Learning the mix

**Question.** When two images look similar in a graph but different in the original features, how much does each similarity tell us about sharing a class?

1. Follow the same setup as Immediate discount. Keep the three-ball shared kernel $K$, the candidate pool and the classifier. Define $q_{ij}=(z_i^\top z_j)^2$ using the graph directions. Center the original training features by their training mean, then scale each to unit length to get $f_i$. Set $r_{ij}=(f_i^\top f_j)^2$.
2. Start with graph share $a=0.5$. For each target $j$ use

$$\omega_j=\frac{1}{1+\sum_{s\in S}\big[a q_{sj}+(1-a)r_{sj}\big]}.$$

3. Select the image maximizing $\sum_j \omega_j[K_{ij}-b_j]_+$. Add it to $S$ immediately and update the best coverage $b_j$ and both sums. After 100 selections receive those labels. Keep them all. Only the next step differs between methods.
4. On every pair of distinct labeled images let $h_{ij}$ be 1 if the two observed labels agree and 0 otherwise. Pick one rule for $a$ and return to step 2.

| Weight | Graph share for the next batch |
|---|---|
| Fixed 50/50 mix | Keep $a=0.5$. This is the parent. |
| Pair gap | For each similarity take the mean on agreeing pairs minus the mean on disagreeing pairs. Clip each difference below at zero to obtain $g_q,g_r$. Set $a=g_q/(g_q+g_r)$. |
| Pair correlation | Use the value $0\le a\le 1$ maximizing the correlation of $a q+(1-a)r$ with $h$. |

For Pair correlation, let $V$ be the $2\times2$ covariance matrix of $q,r$ across pairs and $d$ their two covariances with $h$. If both entries of $v=V^{-1}d$ are positive, use $a=v_1/(v_1+v_2)$. Otherwise take the better endpoint. Fall back to 0.5 for singular $V$, a constant label-agreement indicator or no positive covariance. Pair gap also falls back to 0.5 for two zero gaps.

**Example.** Suppose graph similarities average 0.8 and 0.2 among agreeing and disagreeing pairs, and feature similarities average 0.4 and 0.2. Pair gap uses $a=0.6/(0.6+0.2)=0.75$. A selected image with overlaps 0.8 and 0.2 contributes 0.65 instead of 0.50. If this is the only selection, the target weight drops from 0.667 to 0.606. Selection is the only part affected.

#### Repeated support

**Why try this?** The image giving target $j$ its best coverage $b_j$ already reduces the remaining gain. We ask whether counting that same image again in the support $m_j$ discounts the target too much.

1. Start from Immediate discount above with $S$ empty. Use the same $K$ and $q_{sj}=(z_s^\top z_j)^2$. Set $b_j=m_j=0$. With no selections all corrections $a_j$ are zero.
2. After each selection compute $m_j=\sum_{s\in S}q_{sj}$ and $b_j=\max_{s\in S}K_{sj}$. Choose one correction below.

| Weight | Subtract $a_j$ | Meaning |
|---|---|---|
| Immediate discount | $0$ | Count all overlaps. |
| Exclude owner | $q_{hj}$ for the first selected $h$ reaching $b_j>0$, otherwise $0$ | Omit the image already giving the best coverage. |
| Exclude strongest | $\max_{s\in S}q_{sj}$ | Omit the largest overlap, even outside the ball. |
| Expected repeats | $1-\prod_{s\in S}(1-q_{sj})$ | Estimate the probability of at least one match under independent matches. |

3. Set **$\omega_j=1/(1+m_j-a_j)$**. Pick the remaining image $i$ maximizing $\sum_j\omega_j[K_{ij}-b_j]_+$. Include $i$ in $S$ immediately. Update the scores even when its label is pending. Repeat, receiving labels after each 100 choices. Keep all labels for cosine 1NN. No classifier or annotation influences these choices.

**Example.** Suppose the best coverage comes from A. Its overlap is 0.4 and B's is 0.8. The total is 1.2. The parent weight is $1/2.2=0.455$. Exclude owner subtracts 0.4, giving 0.556. Exclude strongest subtracts 0.8, giving 0.714. Expected repeats subtracts $1-(0.6)(0.2)=0.88$, giving 0.758.

### Uncertainty weights

**Start from Calibrated margin.** These experiments change which images get labeled. Each changes just one term in the same acquisition rule. The MLP and 1NN evaluation stay fixed.

1. **Before seeing any labels**, build the graph directions $z$ and shared votes $K$ in steps 1–3 above. Use the mean of three ball indicators for $A$. Use radii $0.600,0.625,0.650$ on CIFAR and $0.825,0.850,0.875$ on ImageNet50. Start with no selected images ($S$) and no labeled images ($L$). Set $b_j=0$.
2. **First batch.** For the first 100 choices use $u_j=1$, $F_j=1$, $r_{sj}=1$. The support discount below starts immediately, even within this first batch.
3. **Later batches.** Fit the U-Herding classifier on 80% of $L$ and use the other 20% to choose a temperature minimizing calibration error from $0.5,1,2,4,8,16,32$. Apply softmax after dividing the logits by this temperature. For each training image, including earlier selections, record the top two classes $a_j,c_j$ and probabilities $p_{1j},p_{2j}$. Set $u_j=1-p_{1j}+p_{2j}$. Freeze these predictions for 100 choices.
4. **Choose one row below.** Compute $D_j=\sum_i K_{ij}$ once over all candidate centers in the training pool, $D_{\min}=\min_jD_j$, and $\bar u$ as the mean of the current uncertainties over that pool. For Class pair, $d_j=(e_{a_j}-e_{c_j})/\sqrt 2$, where $e_c$ has a one at class $c$ and zeros elsewhere.

| Method | Target multiplier $F_j$ | Overlap factor $r_{sj}$ | Reason |
|---|---|---|---|
| Calibrated margin | $1$ | $1$ | Count every nearby selection. |
| Confidence share | $(D_{\min}/D_j)^{1-\bar u}$ | $1$ | Reduce the influence of dense areas as predictions become more confident. |
| Equal share | $D_{\min}/D_j$ | $1$ | Give every target the same total initial credit across all centers before uncertainty and support. |
| Class pair | $1$ | $(d_s^\top d_j)^2$ | Nearby images can help separate different classes. |
| Winner only | $1$ | $\mathbf1[a_s=a_j]$ | Count only nearby images with the same predicted winner. |

5. **Recompute support** using the current predictions. Give each target its weight and score every remaining image $i$.

$$m_j=\sum_{s\in S}(z_s^\top z_j)^2r_{sj},\qquad \omega_j=\frac{u_j F_j}{1+m_j},\qquad G_i=\sum_j \omega_j[K_{ij}-b_j]_+.$$

6. **Select** the image with largest $G_i$, breaking ties by pool order. Add it to $S$. Immediately update $b_j=\max(b_j,K_{ij})$ and add this image's term to each $m_j$. Repeat until 100 images are waiting. Get all 100 labels, keep them all, set $L=S$, and go back to step 3. The kernels and final weights use five-decimal rounding.
7. **Compare** clean and human labels separately. Each budget uses identical labeled samples for its two evaluations. Cosine 1NN runs to 2,000 and the 300-epoch MLP to 1,400. Compare with Calibrated margin to isolate the change, then with the best of the three reference families at each budget.

**Which labels are visible?** The acquisition classifier sees only labels from completed batches. The separate evaluation MLP fits on every selected label and uses the lab's clean validation split to choose a checkpoint. That split never enters acquisition. Both evaluators score the original clean test labels. The MLP comparison uses the same validation protocol in every arm.

**Example.** A cat–dog target has $u=0.9$. One selected neighbor has squared graph similarity $0.8$ and predicts dog–duck. Calibrated margin gives $0.9/1.8=0.5$. For Class pair the two predictions share one class, so $r=1/4$ and $\omega=0.9/(1+0.8/4)=0.75$. Sharing both classes in either order gives $r=1$, sharing none gives $0$. Winner only sees a different winner and gives $0.9$. If $D_j=4D_{\min}$ and $\bar u=0.5$, Confidence share and Equal share give $0.25$ and $0.125$, respectively.

**Symmetric noise screen.** Repeat Confidence share, Class pair, Winner only, Center and target, Two-round margin, Class rank and their parent unchanged under 20% and 50% noise. Use 1NN every 100 labels to 1,400, and MLP at 400, 800 and 1,400. At 50% noise on ImageNet50, the U-Herding replay differs from its archive from 800 labels onward. Use both for 1NN and show the replay for the matched MLP. The additional NPC comparison uses 1NN with AUM-retained labels.

#### Class rank

**Question.** If the classifier calls an image a cat, does it look like the cats we have labeled already? A less typical cat could help teach the classifier a new appearance.

1. Use exactly the first 100 images, three-radius kernel $K$, unit graph directions $z$ and label access of Calibrated margin. Set $L$ to the images whose labels have arrived. Include pending choices in $S$ but keep them out of $L$ until the batch ends.
2. Center each original training feature by the mean of the eligible training features. Scale to unit length to get $f_i$. After each complete batch, predict a class $c$ for each training target $j$ using the same calibrated classifier as above. No target label is requested here.
3. Let $L_c$ contain the $n$ images already labeled as $c$. Temporarily add the target to this list. Compute its mean and the squared distance of each entry to that mean.

$$\mu=\frac{f_j+\sum_{s\in L_c} f_s}{n+1},\qquad d_i=\|f_i-\mu\|^2.$$

4. Count the target itself and every labeled example no farther from the mean. Divide by $n+1$. Call the result $R_j$. A large value means the target is near the outside of the group.

$$R_j=\frac{1+\sum_{s\in L_c}\mathbf 1[d_s\le d_j]}{n+1}.$$

With zero or one labeled example of that class the rank is 1. Equal distances count together. The temporary entry is discarded immediately. All targets use the same labeled set for this batch.

5. **Only the target signal changes.** Use one row below, holding the signals fixed for the next 100 choices. Here $u_j=1-p_{1j}+p_{2j}$ as in Calibrated margin.

| Weight | Target signal $v_j$ | Predicted class |
|---|---|---|
| Calibrated margin | $u_j$ | The original model supplies the probabilities. |
| Margin times rank | $u_j R_j$ | Top class from the original model |
| Class rank | $R_j$ | Top class from the original model |
| Rank · nearest label | $R_j$ | Class of the labeled image with highest cosine in the original features |
| Rank · class mean | $R_j$ | Class maximizing $f_j^\top \operatorname{unit}(\sum_{s\in L_c} f_s)$ among observed classes |

6. Use $\omega_j=v_j/(1+m_j)$ with $m_j=\sum_{s\in S}(z_s^\top z_j)^2$. Choose the image $i$ with largest $\sum_j \omega_j[K_{ij}-b_j]_+$. Update $S$, $m_j$ and $b_j=\max_{s\in S}K_{sj}$ after **each** selection. After 100 choices receive and keep every label, then repeat step 2. The last two variants change which classifier supplies $c$ during acquisition. Each evaluation still uses the same labeled images and the named evaluation classifier.

**Example.** Suppose the two labeled cats have features $(1,0)$ and $(0,1)$. A candidate cat at $(0.6,0.8)$ is closest to the new mean $(0.533,0.600)$, so $R_A=1/3$. A different candidate at $(-0.8,-0.6)$ is farthest from its own new mean, so $R_B=1$. If each candidate improves only its own target, the remaining gains after discount are 0.9 and 0.5, and both uncertainties are 0.8, Calibrated margin picks A (0.72 vs. 0.40). Class rank picks B (0.30 vs. 0.50).

#### Two consecutive rounds

**Question.** The classifier looks confident now. Did it predict a different class before we got the last batch of labels?

1. Start with the same training pool, kernel and classifier as Calibrated margin. Follow its exact first 200 selections. For images 1–100 no classifier is available. For 101–200 there is just one classifier, so use the original $u_j$. In both cases update support and coverage immediately.
2. At every later batch, keep the last two predicted classes $a_o,a_n$ and the two gaps $g_o,g_n$ for each training target. A gap is the largest class probability minus the second largest. Only two predictions per image need to be stored. No extra training is needed.
3. Set $\bar u=1-(g_o+g_n)/2$. Choose one row to replace the uncertainty in the usual weight. The subscripts for target $j$ are implicit in the table.

| Rule | Uncertainty $v_j$ |
|---|---|
| Calibrated margin | $1-g_n$ |
| Mean uncertainty | $\bar u$ |
| Two-round margin | $\bar u+\mathbf 1[a_o\ne a_n]\min(g_o,g_n)$ |

4. Set $\omega_j=v_j/(1+m_j)$ with $m_j=\sum_{s\in S}(z_s^\top z_j)^2$. Select the image with largest $\sum_j \omega_j[K_{ij}-b_j]_+$. Add it to $S$, update $m_j$ and $b_j$ immediately, and repeat. After 100 choices receive their labels. Keep every label and train the next classifier as above.

**Why the smaller gap?** Imagine each classifier gives its winning class a head start equal to its gap and splits the remaining probability uniformly. When the two predictions agree, the head starts add. When they disagree, they compete. The gap of the averaged predictions becomes $|g_o-g_n|/2$. One minus that gap equals the last row of the table.

**Example.** The previous classifier favored cat by 0.8 and the current one favors dog by 0.6. Calibrated margin gives 0.4. Mean uncertainty gives 0.3. Two-round margin gives $0.3+0.6=0.9$. If both had favored dog, the two-round value would have stayed at 0.3.

#### Center vs. target

The **center** is the candidate image $i$ we might send for labeling. A **target** $j$ is an image it could represent. The two images can have very different classifier uncertainties.

1. Use the same kernel, graph, first 100 choices and classifier as in steps 1–3. Do not change any labels. Compute $u_x=1-p_{1x}+p_{2x}$ for every image $x$. Before the first labels, set every $u_x=1$.
2. Set $m_j=\sum_{s\in S}(z_s^\top z_j)^2$. The only change is the uncertainty factor in the gain

$$G_i=\sum_j \frac{W_{ij}}{1+m_j}[K_{ij}-b_j]_+.$$

| Method | $W_{ij}$ | Which uncertainty counts? |
|---|---|---|
| Calibrated margin | $u_j$ | The target that receives better coverage. |
| Center only | $u_i$ | The image we would actually label. |
| Center and target | $\sqrt{u_i u_j}$ | Both images. One very confident prediction reduces that pair's contribution. |

3. The last two rules also depend on $i$. Factor the center multiplier outside the sum. Round the target weight inside the sum to five decimals and keep the center multiplier at full precision. Pick the maximum. Refresh $m_j$ and $b_j$ immediately for all targets as in step 6. Refit the classifier only after receiving each batch of 100 labels.

**Example.** Suppose A has remaining gain 10 with center uncertainty 0.1 and target uncertainties 0.9. B has remaining gain 8 with both uncertainties 0.6. These gains already include the support discount. Calibrated margin picks A (9 vs. 4.8), Center only picks B (1 vs. 4.8), and Center and target also picks B (3 vs. 4.8). The labeled set changes before either evaluation is run.

#### Confidence discount

Start with the same shared kernel, classifier, first 100 images and batches as Calibrated margin. Let $u_j=1-p_{1j}+p_{2j}$ and $m_j=\sum_{s\in S}(z_s^\top z_j)^2$. Only how the probabilities affect the weight changes. The first batch always uses Immediate discount. After each batch refit the classifier on observed labels as above, refresh $u$ and keep it fixed for 100 choices. After every choice, update $m_j$ and $b_j$ immediately.

| Rule | Weight | Idea |
|---|---|---|
| Immediate discount | $1/(1+m_j)$ | Coverage alone. |
| Calibrated margin | $u_j/(1+m_j)$ | Small class gap gives more attention to a target. |
| Confidence count | $1/(1+m_j(1-u_j))$ | Only the confident fraction of existing evidence counts. |
| Confidence switch | $u_j+(1-u_j)/(1+m_j)$ | Average the full weight and the discounted weight, trusting the discount with probability $1-u_j$. |

When $m=3$ and $u=0.5$, the weights in table order are $0.25$, $0.125$, $0.40$ and $0.625$. The last two coincide at $u=0$ or $1$. Convexity of $1/(1+x)$ means the switch gives at least as much weight as the count. This interpretation uses a model of confidence, with no claim that a top-two gap is a calibrated probability of being correct.

### Ball weights

**Question.** How much should a target's vote shrink when previously selected images already represent it? Keep the same greedy gain $\sum_j\omega_j[K_{ij}-b_j]_+$ from above for every candidate $i$. These rules use only training features to choose the labeled images.

1. **Select the base rule.** MaxHerding keeps its original full-pool Gaussian, and ProbCover keeps its binary ball. Use each one's own first 100 images. Shared votes starts from zero and uses steps 1–3 above with the mean of three ball indicators. On CIFAR use radii 0.600, 0.625, 0.650. On ImageNet50 use 0.825, 0.850, 0.875. The same weight on another base keeps that base's original $K$.
2. **Count representatives.** Let $S$ be all selected images so far, including those awaiting labels. Use the unit graph directions from step 2 above. For each target $j$, set $p_{sj}=[z_s^\top z_j]_+^2$ and $m_j=\sum_{s\in S}p_{sj}$. These similarities approximate how closely $s$ represents $j$.
3. **Choose a weight from the table.** Every rule starts at one for an empty set. Use one for Poisson share when $m_j=0$.
4. **Choose one image.** Take the highest gain among unselected images, breaking ties by pool order. Add it to $S$ and immediately update $b_j=\max_{s\in S}K_{sj}$ and all weights. Repeat until 100 new choices are ready. Observe all 100 labels and keep them. Continue to 2,000 labels.
5. **Evaluate.** Use the same cosine 1NN at every budget. The shared-vote MLP comparison includes Positive square and the rule chosen on training validation, Poisson share, through 1,400 on clean and human labels. All test targets use the original clean labels.

| Rule | Weight $\omega_j$ | Reason |
|---|---|---|
| Positive square | $1/(1+m_j)$ | Split one vote with the estimated number of representatives. |
| Poisson share | $(1-e^{-m_j})/m_j$ | Average the share when the number of matches is uncertain. |
| Independent matches | $\prod_{s\in S}(1-p_{sj})$ | Each image has a separate chance to represent the target. |
| Common threshold | $1-\max_{s\in S}p_{sj}$ | A single uniform threshold decides which images match the target. |

**Why Poisson share?** Model the number of matching images as $X\sim\mathrm{Poisson}(m_j)$. If $X$ images already represent the target, the next one earns a fraction $1/(1+X)$. The expected fraction is $\int_0^1\mathbb E[t^X]\,dt=\int_0^1 e^{m_j(t-1)}\,dt=(1-e^{-m_j})/m_j$. This is a model assumption. For two overlaps of 0.5 each, Positive square gives 0.50, Poisson share 0.632, Independent matches 0.25 and Common threshold 0.50.

#### Ball agreement

For MaxHerding and ProbCover there is a second experiment. Use the same first 100 and the same gains as above. **Update weights only between batches**. Each target $j$ has a ball $B_j$ that includes itself. Radii are 0.600 on BYOL, 0.650 on SimCLR and 0.825 on ImageNet50. Let $a$ be its nearest labeled image in the original feature space. Average the same graph overlaps in the ball.

$$R_j=\frac{\sum_{i\in B_j}p_{ij}}{|B_j|},\qquad M_j=1-p_{aj}.$$

Compare **Ball agreement** $R_j$, **Nearest mismatch** $M_j$ and their product $R_j M_j$. The idea is to prioritize targets whose current representative looks wrong and whose ball contains a better match. With $R_j=0.8$ and $p_{aj}=0.25$, the combined weight is $0.8(1-0.25)=0.60$. This experiment retains the original classification rule and every selected label.

#### Overlap components

In Shared votes, use the same selection steps and $\omega_j=1/(1+m_j)$ as Positive square. Only change how much each selected image adds to $m_j$. The exact identity $p=p^2+p(1-p)$ splits the match strength into two parts.

| Rule | Contribution to $m_j$ | Reason |
|---|---|---|
| Positive square | $p$ | Count both partial and close matches. |
| Overlap variance | $p(1-p)$ | A partial match is uncertain. Check whether these uncertain matches explain the gain. |
| Squared support | $p^2$ | Near-certain matches count most. |

For $p=0.8$, the two contributions are $0.16$ and $0.64$. For $p=0.5$, both are $0.25$. The second rule counts the ambiguous match more strongly. The third favors the close match. The decomposition holds for the count. The final weights are reciprocals and do not add.

#### Disjoint halves

To check sensitivity to the available images, shuffle the eligible training pool with seed 20261216 and split it in half. Restore the original order inside each half. Rebuild the 13-neighbor graph, spectral directions and all coverages entirely within that half. Each CIFAR half contains 22,500 images. ImageNet50 has 28,924 and 28,923. Keep the original test set and validation fold. Neither is available to the selector.

Start at zero and use the shared-vote weights above. Compare with MaxHerding, full-pool U-Herding and ProbCover on each half. U-Herding trains the same acquired-only classifier each round and uses its calibrated top-two margin. The fixed radius is 0.600 on BYOL, 0.650 on SimCLR and 0.825 on ImageNet50. The stronger check allows the best ProbCover radius at each budget among seven values in increments of 0.025, from 0.550 to 0.700 on CIFAR and 0.775 to 0.925 on ImageNet50. Each comparison keeps every selected label and evaluates cosine 1NN in steps of 100 through 1,400 labels.

### Calibrated margin

**Motivation.** A neural classifier can be confident about the wrong class. Keep an image worth labeling if its closest labeled example suggests a different class.

1. **Start from Immediate product.** Use steps 1–3 above with the mean of three ball indicators. Radii are 0.600, 0.625 and 0.650 on CIFAR, or 0.825, 0.850 and 0.875 on ImageNet50. Let $S$ contain all selections and $L$ only those with known labels. Both start empty. The first batch uses $u_j=1$.
2. **Replace the feature votes with a calibrated margin.** After each batch, train the U-Herding acquisition classifier on 80% of $L$. Choose a temperature from $0.5,1,2,4,8,16,32$ minimizing calibration error on the remaining 20%. Divide the logits by that temperature, then apply softmax. For each training target $j$, call its two largest probabilities $p_1,p_2$ and the winning class $c_1$.
3. **Compare two rules.** For Consensus margin only, find the nearest labeled feature to $j$ by cosine similarity. Call its observed class $a_j$. Freeze the multiplier for this batch.

| Rule | Multiplier $u_j$ |
|---|---|
| Calibrated margin | $1-(p_1-p_2)$ |
| Consensus margin | $1-(p_1-p_2)\mathbf1[c_1=a_j]$ |

4. **Keep the rest fixed.** Compute $m_j=\sum_{s\in S}(z_j^\top z_s)^2$, $\omega_j=u_j/(1+m_j)$. Select the available image maximizing $\sum_j \omega_j[K_{ij}-b_j]_+$. Break ties by pool order. Immediately update $S$, $m_j$ and $b_j=\max_{s\in S}K_{sj}$, even before observing any new labels.
5. **After 100 selections** reveal their labels and add them all to $L$. Evaluate cosine 1NN through 2,000 and a separate 300-epoch CPU MLP trained on all labeled images through 1,400. Repeat from step 2. Keep every label.

**Example.** The network says cat with 0.8 and dog with 0.1. The closest labeled image is a dog. With $m_j=1$, Calibrated margin gives this target $(1-0.7)/2=0.15$. Consensus margin gives it $1/2=0.50$. A competing target with weight 0.30 and the same coverage gain wins under the first rule and loses under the second.

**Scorecard.** The three reference families are MaxHerding, U-Herding and ProbCover. The MLP evaluation now includes the same published U-Herding selections used in the 1NN comparison. Full-pool U-Herding is a separate control. Each classifier gets its own strongest reference at each budget. A joint win requires both gains to be strictly positive at that same budget.

### Angular overlap

**Question.** If we label another image with the same features, how much new information do we get? Give targets a smaller vote when many selected images already resemble them.

1. Build the shared-vote matrix $K$ in steps 1–3 above, using the fraction of three balls that contain each image. The radii are $0.600,0.625,0.650$ for CIFAR and $0.825,0.850,0.875$ for ImageNet50. Begin with no selected images. Each target $j$ starts with zero credit $b_j$ and support $m_j=0$.
2. Set $\omega_j=1/(1+m_j)$. Select the available image maximizing $\sum_j\omega_j[K_{ij}-b_j]_+$. Break ties in pool order. Set $b_j\leftarrow\max(b_j,K_{ij})$.
3. **Change only the amount of support the new image adds.** Immediately update $m_j\leftarrow m_j+r_{ij}$ for all $j$, even before getting the label. Let $a=z_i^\top z_j$ be graph similarity and $d=f_i^\top f_j$ be similarity between mean-centered, unit-length training features. Every rule uses the same shared credit $K$.
4. Repeat step 2. Collect labels after every 100 choices. No labels enter the selection order. Use every observed label for the same classifier in each comparison.

| Method | Added support $r_{ij}$ | Reason |
|---|---|---|
| Immediate discount | $a^2$ | Count strong graph similarity as redundant. |
| **Positive square** | $[a]_+^2$ | Opposite directions no longer represent one another. |
| **Angular buckets** | $p(a)^h$ | Count the probability of sharing a bucket. |
| **Above chance** | $[p(a)^h-2^{-h}]_+/(1-2^{-h})$ | Remove the contribution from unrelated directions. |
| Immediate average overlap | $(a^2+d^2)/2$ | Average redundancy across graph and feature views. |
| **Two views** | $(p(a)^h+p(d)^h)/2$ | Change the overlap measure in Immediate average overlap. |

For a random plane through the origin, the chance that two vectors land on the same side is $p(a)=1-\arccos(a)/\pi$. With $h=\lceil\log_2 C\rceil$ independent cuts there are at least $C$ possible buckets, where $C$ is the class count. The chance of agreeing on every cut is $p(a)^h$. We compute this [angular hashing probability](https://www.cs.princeton.edu/courses/archive/spring04/cos598B/bib/CharikarEstim.pdf) directly. No random samples are needed.

**Example.** A single selected image has graph cosine $-0.5$ with a target. Immediate discount adds $0.25$, giving weight $0.8$. Positive square adds zero, leaving weight $1$. With 100 classes, Angular buckets adds $(1/3)^7$ and leaves weight about $0.99954$.

### Revisiting neighborhoods

**Start with ordinary ProbCover.** An image covers training images in its fixed-radius ball, including itself. Pick the image covering the most still-uncovered targets. Mark those targets covered immediately. Repeat until the first batch of 100, then collect labels. The fixed radii are $0.600$ for CIFAR BYOL, $0.650$ for CIFAR SimCLR and $0.825$ for ImageNet50. All new rules here start with those same 100 images.

1. For each observed class $c$, normalize the sum of the labeled feature vectors of that class. Call it $\mu_c$. Give each training image $t$ the provisional class $p_t=\arg\max_c x_t^\top\mu_c$. This prediction is for selection only.
2. For a target $j$, find its nearest labeled image $l(j)$ and the 13 nearest other training images $N_j$. Let $C_j$ contain the observed labels in its ball, and $n_j$ count the images with those labels in the ball, including repeats. Compute
$$D_j=\sum_{t\in N_j}\mathbf1[p_t\ne \tilde y_{l(j)}],\qquad M_j=\sum_{t\in N_j}\mathbf1[p_t\notin C_j].$$
3. **Closer disagreement** gives $j$ weight $D_j$. An available center $i$ can earn this vote only if it is in the target's ball and closer than its nearest labeled image. Write $T_i=\{j:d(i,j)<r,\ d(i,j)<d(l(j),j)\}$. Use empty $U$ at the start of each batch. Select the center maximizing $\sum_{j\in T_i\setminus U}\omega_j$, then add $T_i$ to $U$. A target votes at most once in the batch. A covered target can vote again next batch if a new image is closer.
4. Keep the predictions and weights fixed through each 100 choices. If no positive weight remains, use unit weight on eligible remaining targets. Break ties by pool order. Collect all 100 labels. Never relabel or filter an image. Repeat steps 1–4 to 2,000.

**Center selection** changes who can receive votes. Space between batches requires the center to be outside the balls of all earlier labeled images. Space every selection also excludes the balls of pending selections after the first batch. Both keep $D_j$. On a line with a label at 0 and radius 1, a new center at 1.2 is eligible. It can improve a target at 0.8 but cannot get closer to a target at 0.4. The two controls begin directly from ordinary ProbCover. ProbCover with spaced batches changes center eligibility alone. Disagreement on uncovered only changes unit votes to $D_j$ alone. Both controls keep the usual rule that a covered target can never vote again.

**Vote decay** keeps $T_i$ unchanged and modifies $\omega_j$.

| Rule | Weight | Purpose |
|---|---|---|
| Missing class | $M_j$ | Ask for classes the ball lacks. |
| Stop after two | $M_j\mathbf1[n_j<2]$ | Limit repeated visits. |
| Halve after each label | $M_j2^{-n_j}$ | Reduce the votes gradually. |
| Estimated error discount | $M_j e^{n_j}$ | Give less credit if a reliable label is likely present. |
| First repeat free | $M_j e^{[n_j-1]_+}$ | Discount starting at the second label. |
| Count only | $13 e^{n_j}$ | Check if counting observations is enough. |

Here $e$ denotes estimated label error. For each labeled image, compare its observed label to the closest **other** labeled image. If the fraction agreeing is $a$ and the dataset has $C$ classes, use
$$e=1-\frac{1+\sqrt{\max(0,(C-1)(Ca-1))}}{C}.$$
The estimate assumes same-class pairs and independent symmetric noise. Real neighbors can differ, so this is approximate. With two labels in a ball and 8 of 13 neighbors predicting an absent class, Missing class gives 8, Halve gives 2 and Stop after two gives 0.

**Region cap** changes only how disagreement votes add up in a batch. Group targets by the same nearest labeled image. In each region, the maximum total credit equals the most votes a single eligible center could reach there at the start of the batch. Take the smaller of the new votes and the region’s remaining credit, then sum over regions. For a cap of 20 with 16 votes already claimed, 12 more votes add only 4. Cap covered targets only leaves the votes of uncovered targets unrestricted. Reset the caps at the next batch.

### Vote uncertainty

**Idea.** An image with four equally strong neighbors supporting the same class has more evidence than one with a single strong neighbor. A close contest between classes should keep the image worth labeling. **Feature votes** estimates that uncertainty from the labeled images. **Feature votes with discount** also considers how much of the neighborhood is already represented.

1. **Start.** Keep the shared-vote kernel $K$ from steps 1–3 above. Average the three ball indicators before computing $K$. The radii are 0.600, 0.625, 0.650 for CIFAR and 0.825, 0.850, 0.875 for ImageNet50. Set every weight to one for the first 100 selections. No labels are available during that batch.
2. **Compute the votes.** Center each unit feature $x_i$ by the mean of the eligible training features and normalize it again to get $f_i$. For each target $j$ and each already labeled image $i$ in $L$, let $t_i=[f_j^\top f_i]_+^2$. Add up votes by the observed class, including zero totals for classes without votes.

$$a_c=\sum_{i\in L:\,\tilde y_i=c}t_i,\quad A=\arg\max_c a_c,\quad B=\arg\max_{c\ne A} a_c.$$

3. **Measure uncertainty.** The gap $d$ measures how far the leader is ahead of its closest rival. The sum $v$ grows when that lead depends on a few large contributions. Set $u_j=1$ if $v=0$.

$$d=a_A-a_B,\qquad v=\sum_{i\in L:\,\tilde y_i\in\{A,B\}}t_i^2,\qquad u_j=\frac{v}{v+d^2}.$$

4. **Change only the target weight.** Use $m_j=\sum_{i\in L}(z_j^\top z_i)^2$ and $a_j=1/(1+m_j)$ from the batch discount above. The table shows alternatives, each tested as one fixed rule.

| Rule | Target weight | Motivation |
|---|---|---|
| Unit weight | $1$ | Isolate the shared kernel |
| Batch discount | $a_j$ | Give less weight to regions with more labeled representatives |
| Feature votes | $u_j$ | Prefer targets with fragile class predictions |
| Feature votes with discount | $a_j u_j$ | Require uncertainty and limited coverage |
| Bounded boost | $a_j(1+u_j)$ | Keep the coverage vote and at most double it |
| Added evidence | $u_j/(1+m_j u_j)$ | Add the graph count to the effective class evidence |

5. **Select.** Hold all weights fixed for 100 choices. Choose the unselected $i$ maximizing $\sum_j\omega_j[K_{ij}-b_j]_+$ and update $b_j=\max(b_j,K_{ij})$ immediately. Only then move on to the next choice. At the end of the batch get the 100 labels together, add them all to $L$ and return to step 2. Use every label for the unchanged 1NN or MLP evaluation. No rechecks.

**Example.** Four cat votes of 0.25 give $d=1$, $v=0.25$ and $u_j=0.2$. One cat vote of 1 gives the same gap but $v=1$ and $u_j=0.5$. Two votes of 0.5 for different classes tie and give $u_j=1$. If $m_j=1$ in each case, the combined weights are 0.10, 0.25 and 0.50. For equal new credit, the last target has the most influence.

**Why this formula?** Freeze the leading two classes. Multiply each contribution independently by a random number with mean one and variance one. The new gap has mean $d$ and variance $v$. For a positive lead, Cantelli's inequality bounds the probability of losing that lead or tying by $v/(v+d^2)$. This measures sensitivity to a hypothetical change in the votes. It does not predict the actual probability of a wrong label.

**Vote formula** changes the way $u_j$ is computed. **Effective graph votes** uses $t_i=(z_j^\top z_i)^2$ in steps 2–3. **Count variance** uses those same votes and replaces $v$ by $a_A+a_B$, the variance of the gap for independent Poisson counts. **Ridge votes** uses signed coefficients $t=f_j^\top F_L^\top(I+F_L F_L^\top)^{-1}$, where the rows of $F_L$ are the centered unit features of labeled images. For tied totals choose the lowest class ID first.

#### Immediate product

This timing experiment uses the same kernel, class votes and uncertainty from steps 1–3. The first selection has unit weights. **Start discounting as soon as the first image is selected**, even while its label is unknown.

1. Let $S$ include all selected images, including pending choices, and $L$ include only images with observed labels. At the start of a batch compute $u_j$ from $L$ alone, with $u_j=1$ for the first batch.
2. Set $s_j=\sum_{i\in L}(z_i^\top z_j)^2$. Track $m_j=\sum_{i\in S}(z_i^\top z_j)^2$. The first count is fixed until more labels arrive. The second grows with every selection.
3. Pick the available image maximizing $\sum_j\omega_j[K_{ij}-b_j]_+$. Update $b_j$ as before, then immediately increase $m_j$ by the new squared graph similarity.
4. After 100 choices reveal their labels. Repeat from step 1 up to 2,000. Keep all labels. Both new orders share the first 100 with Immediate discount.

| Weight | Formula | Change |
|---|---|---|
| Feature votes with discount | $u_j/(1+s_j)$ | The batch product updates both terms only when labels arrive. |
| Immediate discount | $1/(1+m_j)$ | Count pending choices without using their labels. |
| **Immediate product** | $u_j/(1+m_j)$ | Apply the same feature uncertainty to the current discount. |
| **Support-weighted uncertainty** | $\frac{1+s_ju_j}{1+s_j}\frac{1}{1+m_j}$ | Give the uncertainty less influence if few labeled examples represent the target. |

**Example.** Two equal-credit targets have $u=0.6$ and $u=0.5$. Both have $s=1$. A pending image represents only the first, so their current supports become 2 and 1. The batch product gives them 0.30 and 0.25, favoring the first. Immediate product gives them 0.20 and 0.25, favoring the second. No label from the pending image entered the calculation.

**Original kernels** keeps ordinary ProbCover or full Gaussian MaxHerding intact and applies each weight ($1$, $a_j$, $u_j$, $a_j u_j$) to exactly that kernel. Each comparison begins with its own reference's original 100 labels. The shared-vote comparison changes the credit kernel as well as the weight relative to ordinary ProbCover. The same-kernel control isolates the contribution of the weight itself.

#### Vote follow-ups

On **Vote uncertainty → Vote follow-ups** the first three comparisons change one part of **Feature votes with discount** above. Keep the same three radii, graph, first 100 images, batches, labels and classifier. The selector sees only labels from completed batches. For each target recompute steps 2–4 at the start of every batch and apply the same greedy step 5. **Shortlist** shows one winner each from the vote-distance and reliability validation screens.

**Vote distances.** Local and global covariance change only how the votes measure similarity. Define $r_i=x_i$ for global or $r_i=x_i-\frac1{13}\sum_{t\in N_{13}(i)}x_t$ for local. Use only eligible training images. Set

$$D=\frac1N\sum_i(r_i-\bar r)(r_i-\bar r)^\top,\qquad f_i=\operatorname{unit}(D^{-1/4}(x_i-\bar x)).$$

Floor eigenvalues at one millionth of their mean before the negative power. This reduces the influence of directions that vary a lot. Keep ordinary classifier features unchanged. **Nearest disagreement** keeps the original features. If the raw closest labeled image predicts a different class from $A$, set $u_j=1$. Otherwise use step 3 unchanged. If a target has $m_j=2$ and $u_j=0.4$, disagreement increases its weight from $0.4/3$ to $1/3$.

**Class counts.** Let $n_c$ count observed labels of class $c$ and $r=|L|/C$. Recompute both the totals and the squared votes after rescaling. The first two rules test whether a class leads simply because it cast more votes.

| Weight | Single change |
| --- | --- |
| Class means | Divide each vote for $c$ by $n_c$. A class with no labels still has zero votes. |
| Smoothed class means | Divide each vote for $c$ by $n_c+r$ to reduce the effect of a single example. |
| Leading class discount | Keep the old votes and multiply $a_j u_j$ by $2r/(n_A+r)$ when a class has positive votes. If the leader has three times the average count, this halves the weight. |

**Reliability.** For each labeled image $i$, temporarily exclude it and predict its observed label using the other labeled images. Set $h_i=1$ when correct and 0 otherwise, including no evidence. Estimate the probability $q$ of keeping a vote. High agreement makes a large lead more convincing.

| Weight | How to estimate $q$ |
| --- | --- |
| Nearest agreement | Predict by raw 1NN. Use $(1+\sum_i h_i)/(2+|L|)$. |
| Vote agreement | Predict by the feature votes in step 2. Use the same fraction. |
| Local agreement | Use the vote predictions and $q_j=(1+\sum_i t_i h_i)/(2+\sum_i t_i)$. |

If each contribution survives independently with probability $q$, the perturbed gap between the original top two classes has mean $qd$ and variance $q(1-q)v$. Use its one-sided variance bound in the weight.

$$u_j(q)=\frac{(1-q)v}{(1-q)v+q d^2},\qquad \omega_j=\frac{u_j(q)}{1+m_j}.$$

Use $u_j=1$ for zero evidence. At $q=1/2$ this recovers the earlier product. If 8 of 10 predictions agree, $q=9/12$. For $d^2=v>0$, uncertainty falls from 0.5 to 0.25. This is a model of perturbed votes. It gives no guarantee about actual annotation quality.

**Label-free overlap.** Start instead from **Batch discount**. Keep the same kernel. For each selected image $i$ and target $j$, let $s=z_i^\top z_j$ compare graph directions and $t=f_i^\top f_j$ compare centered features. Compute

$$m_j=\sum_{i\in L} r_{ij},\qquad \omega_j=\frac1{1+m_j}.$$

| Variant | Overlap $r_{ij}$ | Why |
| --- | --- | --- |
| Batch discount | $s^2$ | Count repeats of a graph direction |
| Feature overlap | $t^2$ | Count repeats in the image features |
| Joint overlap | $[s]_+[t]_+$ | Require positive similarity in both |
| Average overlap | $(s^2+t^2)/2$ | Give each view an equal say |

For $s=0.8,t=0.4$, one selection adds 0.64, 0.16, 0.32 or 0.40 respectively. No observed label enters these choices. A label still enters evaluation after the batch. **Immediate timing** compares average overlap with the graph-only discount when both refresh $m_j$ after every selection, including images waiting for labels. Their first image is shared. Their first 100 can differ. Compare immediate average with batch average to isolate update timing alone.

**Reading the comparisons.** The plotted results use the original paired annotation vectors. The 200-draw tables apply only to fixed label-free orders. The same clean test images, budgets and training-image flips are paired within each draw. For symmetric noise at rate $p$ and $C$ classes, the expected 1NN difference between two such fixed orders is the clean difference multiplied by $1-pC/(C-1)$. U-Herding can change its choices when a label changes, so it appears in the measured charts only. Official human labels have their own condition.

### Shared votes + discount · comparisons

#### What to compare

| View | What changes |
|---|---|
| Original radii | Shared-vote controls use 0.600 BYOL, 0.650 SimCLR, Barlow and MoCo, and 0.850 ImageNet50. Stronger fixed ProbCover results still count. |
| Validation radii | Use the radius selected for ordinary ProbCover by its previous clean validation sweep. BYOL and MoCo use 0.625. The other three stay the same. The validation set costs extra labels. |
| Finer sweep | The finer test-based sweep shifts MoCo to 0.625 and ImageNet50 to 0.825. Both arms change together. Mutual keeps only two-way peer links when dividing votes. |
| Radius and weight | Compare single and averaged balls, training-only radius choices, target weights and immediate updates. |
| Immediate checks | Check the evaluation split, 25 smaller pools, 200 paired noise draws and the MLP. |
| Target agreement | Check class votes, volume corrections, nearest matches and two unmodified kernels. |
| Components | Hold each $K$ fixed. Compare scalar and unit weights on plain balls, Gaussian, agreement alone, sharing alone and the full affinity. |
| Paper checks | Include released U-Herding, calibrated ProbCover and TypiClust where verified. The scorecard adds the strongest of six Fermat controls. |
| Smaller pools | Rebuild the full selector on five overlapping 80% training subsets. Compare to ProbCover on exactly those images. |
| MLP check | Reuse the same selected images and observed labels. Change only the evaluation classifier. |

**Leverage alternative.** With $M=I+\sum_{\ell\in L}z_\ell z_\ell^\top$, leverage uses $\omega_j=z_j^\top M^{-1}z_j$. By the determinant lemma, adding $z_j$ multiplies $\det(M)$ by $1+\omega_j$. The scalar approximation above is $1/(z_j^\top M z_j)$ and needs no matrix inverse. If class directions are orthogonal and a class already has $k$ identical representatives, both weights are exactly $1/(1+k)$. Reverse leverage uses $2-z_j^\top M^{-1}z_j$.

**Local simplifications.** In Components → Shared votes without agreement, try $1/(1+c_j)$ with no eigenvectors. Let $n_t=\sum_{\ell\in L} A_{\ell t}$. Ball count uses $c_j=n_j$, average count uses $c_j=\sum_t P_{tj}n_t/\sum_t P_{tj}$ and total credit uses $c_j=\sum_t P_{tj}n_t$.

**Radius and weight → Three radii · immediate.** This variant uses the same graph and the same greedy score. Two details change relative to the original shared-vote discount.

1. Replace the hard ball by the fraction of three balls containing $t$. Use $R=\{0.600,0.625,0.650\}$ on CIFAR-100 and $R=\{0.825,0.850,0.875\}$ on ImageNet50. Each set uses the middle three entries in an existing seven-radius grid. At distance $0.610$ on CIFAR, two balls include the image, giving $A_{it}=2/3$. This reduces the jump at a single threshold.

$$A_{it}=\frac{1}{|R|}\sum_{r\in R}\mathbf1[\|x_i-x_t\|_2<r].$$

2. Every selection updates the weight, even before the label is known. Initialize $m_j=b_j=0$ and $S=\varnothing$. Use $K$ from step 3 with this $A$. To select the next image compute

$$i^*=\arg\max_{i\notin S}\sum_j\frac{[K_{ij}-b_j]_+}{1+m_j}.$$

   Add $i^*$ to $S$. For **every** $j$ set $b_j\gets\max(b_j,K_{i^*j})$ and $m_j\gets m_j+(z_{i^*}^\top z_j)^2$. Repeat until the batch reaches 100. Then get all 100 labels, keep all previous labels and evaluate. Continue from the same $b,m,S$. The discount uses the selected features only. None of the 100 annotations is revealed early.

   Suppose a just-selected image matches a target’s graph direction exactly. Even though the label is pending, $m_j$ goes from 0 to 1 and $\omega_j$ drops from 1 to $1/2$. The batch version waits for all 100 labels. This timing change alone can alter the very first batch. A stale candidate score is an upper bound because both its remaining credit and every target weight can only fall. Recompute the top score until a freshly scored candidate leads, breaking ties by pool index. This gives the same choices as rescoring every candidate at every step. The implementation rounds both $K$ and $\omega$ to the nearest $10^{-5}$.

**Controls.** Ordinary coverage uses $K=A,\omega=1$. Unit weight uses the same shared $K$ and $\omega=1$. Batch discount uses the same $K$ and updates $m$ only at batch boundaries. Original, validation and finer radius · immediate each use one radius from the schedule above. The last two use extra information from validation or test data. No radius is selected separately per noise level.

**All other radius and weight rules.** Keep the batch update. Vary one choice relative to the indicated control.

| Rule | Change and motivation |
|---|---|
| Three or seven radii | Average binary ball memberships over the middle three or all seven grid values. The grids step by 0.025 from 0.550 through 0.700 on CIFAR and 0.775 through 0.925 on ImageNet50. |
| Half power and double power | Use the three-radius average. Change the weight to $(1+m_j)^{-1/2}$ or $(1+m_j)^{-2}$ to weaken or strengthen the discount. |
| Close matches | Use the three-radius average and $m_j=\sum_{\ell\in L}[z_j^\top z_\ell]_+^4$. A cosine of 0.5 contributes 1/16 instead of 1/4. |
| Closest 13 | Each $t$ can be covered by itself or its 13 nearest other images, including in sparse regions. |
| Mean degree 13 | Use the smallest common radius giving at least 13 other neighbors per image **on average**, including distance ties. |
| Graph agreement | For each grid radius run ordinary ProbCover on training features. For each $j$ find its nearest selected image $s$ other than itself. Average $a_{js}=[z_j^\top z_s]_+$ over the training pool and the 14 budgets up to 1,400. Keep the radius with the highest mean, favoring smaller radii in ties. |
| Agreement and distance | In the preceding mean replace $a_{js}$ with $a_{js}\exp(-\|x_j-x_s\|^2)$. Distant representatives count less. |
| Agreement and consensus | Instead multiply $a_{js}$ by the squared norm of the average graph direction among the 13 closest other images to $s$. Conflicting directions reduce confidence. |
| Distance alone | Use only $\exp(-\|x_j-x_s\|^2)$ in that mean to isolate raw proximity. |

**Relative occupancy.** A common direction may need more labeled examples. For either immediate kernel, let $C$ be the number of classes and $N$ the number of training images. Compute $e_j=\frac{C}{N}\sum_t(z_j^\top z_t)^2$ over **the entire eligible training pool**, once. Replace the immediate weight by $1/(1+m_j/e_j)$. If $e_j=2$ and $m_j=1$, the weight is $2/3$ instead of $1/2$. With balanced, orthogonal class directions $e_j=1$ and the two rules agree. The scorecard’s **Vs. immediate** column isolates this change.

**Immediate checks.** Each check reuses the same labels in both arms.

* **Test and validation** measures the same frozen selections on two disjoint sets of evaluation images. The validation split informed earlier radius studies. Neither split is a new independent benchmark.
* **Smaller training pools** rebuilds the graph and selects from scratch in five overlapping 80% subsets per feature bank. Every subset has its own paired coverage controls.
* **MLP and 1NN** applies the original 300-epoch CPU classifier and cosine 1NN to the same labeled images. This check covers clean data and CIFAR-100N.
* **Noise replay** covers only strategies that choose images without seeing annotations. If clean 1NN accuracy is $a$ as a fraction, symmetric noise at rate $\rho$ keeps each correct prediction with probability $1-\rho$ and fixes each wrong prediction with probability $\rho/(C-1)$. Thus

$$\mathbb E[a_{\mathrm{noisy}}]=(1-\rho)a+\rho(1-a)/(C-1).$$

For asymmetric noise use the fraction of test images whose nearest selected image would be correct after its class changes to the prescribed successor, in place of $(1-a)/(C-1)$. For each rate also draw 200 fresh training label vectors, sharing each draw across methods, budgets and encoders of the same dataset. One fixed control can win on average while different controls win individual draws. The scorecard reports both comparisons. Clean and official CIFAR-100N use their observed labels. U-Herding and NPC require rerunning label-dependent acquisition, so their measured scores remain in **Radius and weight**.

**Target agreement → Class votes.** Test whether a group of labels that disagree should count less than a group that agree. Keep the three radii, $P$, $K$, greedy gain, label schedule and classifier fixed. For **each** batch do the following.

1. Use only the labels from completed batches $L$. With no labels all weights are one. For each target $j$, give a labeled image $\ell$ a vote of $(z_j^\top z_\ell)^2$ for its observed class $\tilde y_\ell$. Sum the votes by class.

$$a_{jc}=\sum_{\ell\in L}\mathbf 1[\tilde y_\ell=c](z_j^\top z_\ell)^2.$$

2. Let $m_j=\sum_c a_{jc}$. Call the largest class total $h_j$ and the second largest $s_j$. Include zero totals for unseen classes. Equal leaders give $h_j=s_j$.
3. Pick **one** weight from the table. Keep it fixed while selecting 100 images. Start each new selection with the current $b_j$, compute $G_i=\sum_j \omega_j[K_{ij}-b_j]_+$ over the entire pool and choose the unselected image with largest $G_i$. Set $b_j\gets\max(b_j,K_{ij})$ immediately for all targets. After the batch, reveal its annotations, add them to $L$ and repeat. Keep every label for evaluation.

| Weight | $\omega_j$ | Why | Two cat votes and two dog votes |
|---|---|---|---|
| Unit weight | $1$ | Isolate the kernel | $1$ |
| Batch discount | $1/(1+m_j)$ | Count every vote | $1/5$ |
| Leading class | $1/(1+h_j)$ | Count the votes supporting the most common class | $1/3$ |
| Lead over runner-up | $1/(1+h_j-s_j)$ | Let opposing votes cancel | $1$ |
| Disagreeing share | $1-h_j/(1+m_j)$ | Give more weight to a large minority, plus one initial uncertainty vote | $3/5$ |

If all four votes agree, every discount in this table gives $1/5$. To see why the choice matters, suppose image A adds one unit of coverage for the tied target, while B adds two units for the unanimous target. The batch discount gives A a gain of $0.2$ and B a gain of $0.4$, so **B wins**. The lead over runner-up gives A a gain of $1$ and B a gain of $0.4$, so **A wins**. These calculations use only observed labels.

**Volume correction.** Broader graph directions can contain several classes. Use $e=\max(1,e_j)$ from relative occupancy. For volume blend use the count $m_j-(m_j-h_j)/e$. For volume cap use $\min(m_j,eh_j)$. Both give $\omega_j=1/(1+\text{count})$. In the tied example with $e=2$ the two counts are 3 and 4. Both rules agree with leading class if $e=1$.

**Nearest match.** Instead of using the class annotations, find the nearest already labeled image $a$ to target $j$ by raw cosine. Set $q=[z_j^\top z_a]_+^2$ and keep $m_j$ from the batch discount. Match-adjusted count uses $1/(1+qm_j)$, smoothed mismatch uses $1-qm_j/(1+m_j)$ and mismatch alone uses $1-q$. When $q$ is small, these treat the target as poorly represented. With zero labels, set all weights to one.

**Within batch.** Start from the immediate discount with the same three radii. Split the selected images into $L$ with known labels and $B$ awaiting labels. Use $m_j,h_j$ from the class votes above, computed only on $L$.

1. Before each selection set $p_j=\sum_{i\in B}(z_j^\top z_i)^2$. This is zero when the batch is empty.
2. The **immediate discount** uses $1/(1+m_j+p_j)$. **Leading class + pending images** changes only $m_j$ to $h_j$, so $\omega_j=1/(1+h_j+p_j)$. This assumes, temporarily, that all pending images could support the same class. After two cat votes, two dog votes and one pending vote of size one, the two weights are $1/6$ and $1/4$.
3. Pick the unselected image maximizing $\sum_j\omega_j[K_{ij}-b_j]_+$. Update $b_j$ and add the image to $B$ immediately. Once $B$ contains 100 images, receive their labels, move them to $L$, clear $B$ and recompute the class totals. No labels are used early.
4. **First-batch check** chooses one of the two rules once. For each of the first 100 images, predict its class from the other 99 by giving each squared direction vote to its observed class. Count how often the class with the largest total matches the held-out label. Use leading class with pending images if more than 50 match. Otherwise, use the immediate discount. With no votes, count the prediction as incorrect. Break positive ties by the lowest class index. The 50% cutoff was chosen after looking at the training diagnostic. This check can be sensitive to how many classes fit in the first batch.

5. **Unit weight after 100** uses the same first 100 images and then sets every $\omega_j=1$. It tests how much the discount helps after the first batch.

**Original kernels.** Keep the selected kernel exactly the same for the unit, batch discount, leading class and lead over runner-up arms. ProbCover uses the strongest fixed radius from its earlier sweep. MaxHerding uses the full Gaussian objective. The third selector uses the three-radius shared kernel. Each group begins from its own original 100 and uses the same 1NN classifier on every labeled image. This isolates the change in $\omega$. The direct replay includes clean data and the official human labels. The class-vote curves on the shared kernel also include the synthetic runs for the two shortlisted rules.

**Evaluation.** The 1NN score uses the observed label on the closest selected image. For the MLP, the first 100 are identical across all the shared batch rules, so we reuse that fit after checking both the image order and the observed labels. For 200–1,400 labels, refit the unchanged 300-epoch model on each selected prefix. The leading-class and lead-over-runner-up rules were shortlisted for this check. The first-batch safeguard also has MLP scores. We recompute each changed prefix and reuse the original immediate fit for identical prefixes.

**How to read the evidence.** Compare each rule with its own unit-weight parent to isolate the weight. Use the best-of-three column to test it against MaxHerding, full-pool U-Herding and the strongest fixed ProbCover settings. These results are exploratory. The test set has been inspected across many selectors and radius sweeps.

---

### Vote balance

**Question.** When should we select another image near a region that already has a label? The classifier stays fixed within each comparison. Every method in this study uses the labels it receives. NPC alone uses its AUM filter.

#### Target weights and class votes

1. Normalize each eligible training feature $x_i$ to length one. Build a ball $B_j$ around every training image $j$ and record its 13 closest **other** training images $N_j$. Neighbors may lie outside the ball. Use the same fixed ProbCover radius for every arm in a bank.

| CIFAR BYOL | CIFAR SimCLR | CIFAR MoCo | CIFAR Barlow | ImageNet50 BYOL |
|---:|---:|---:|---:|---:|
| 0.600 | 0.650 | 0.625 | 0.650 | 0.825 |

2. Start with no labels. Select the first 100 images by ordinary ProbCover. Each step picks the center covering the most as yet uncovered training images. Get the 100 annotations together. $L$ now holds the labeled images, and $y_i$ is the observed annotation of $i$.
3. Find the nearest labeled image $\ell(j)$ to every target. Let $a_j=y_{\ell(j)}$, $n_j=|L\cap B_j|$ and $O_j=\mathbf1[n_j=0]$. Build one vector for each **observed** class using training labels only. In the default rule, $h_i=x_i$.

$$s_c=\sum_{i\in L:y_i=c}h_i,\qquad p_t=\arg\max_c h_t^\top\mathrm{unit}(s_c),\qquad D_j=\sum_{t\in N_j}\mathbf1[p_t\ne a_j].$$

4. Choose one target weight from the table. For the discounted variants, $z_j$ is a unit vector describing the training neighborhood. Construct the directed 13-neighbor adjacency $A$, set $W=A+A^\top$ and $Q=\operatorname{diag}(W\mathbf1)$. Take the top $C$ eigenvectors of $Q^{-1/2}WQ^{-1/2}$, with $C$ the number of classes. Normalize each row to get $z_j$. Then $m_j=\sum_{i\in L}(z_j^\top z_i)^2$ counts how strongly the labeled images already represent this direction. Define $F_j=13O_j+(1-O_j)D_j$ and $C_j=\{y_i:i\in L\cap B_j\}$.

| Rule | Weight $\omega_j$ | Motivation |
|---|---|---|
| Closer · disagreement | $D_j$ | Seek a closer image when peers dispute the nearest annotation. |
| Coverage first | $F_j$ | Give uncovered targets all 13 votes. |
| Discounted disagreement | $D_j/(1+m_j)$ | Reduce duplicate visits to well represented regions. |
| Discounted coverage first | $F_j/(1+m_j)$ | Balance coverage and repeated visits. |
| Discounted ProbCover | $1/(1+m_j)$ | Isolate the discount using the original uncovered-only ProbCover rule. |
| Disagreement as tiebreaker | $(13N+1)O_j+D_j$ | One uncovered target outweighs all possible disagreement votes across $N$ training images. |
| Missing class | $\sum_{t\in N_j}\mathbf1[p_t\notin C_j]$ | Count proposals with no nearby label of that class. |
| At most two observations | $F_j\mathbf1[n_j<2]$ | Drop a target's weight after two labels fall in its ball. |

**Example.** A target's 13 neighbors predict 8 dogs, 4 cats and 1 duck. The closest label is cat. Disagreement gives 9 votes. If the ball already contains cat and dog, missing class gives 1 vote for duck and the two-observation rule gives 0. An image can still be selected because of votes from other targets.

5. Freeze the weights for a batch. An unlabeled candidate $i$ can claim a target only inside its ball and strictly closer than the previous nearest labeled image. Let $T$ initially contain the unlabeled targets. Choose

$$i^*=\arg\max_{i\ \mathrm{available}}\ \sum_{j\in T}\omega_j\mathbf1[i\in B_j]\mathbf1[\|x_i-x_j\|<\|x_{\ell(j)}-x_j\|].$$

Remove the winner from consideration and remove its eligible targets from $T$. Repeat until 100 images are selected. If every remaining gain is zero, use unit weights on remaining eligible targets. Discounted ProbCover instead keeps only previously uncovered targets and uses ordinary ball coverage. The two-observation rule limits **votes**, not the number of selected images in a ball. The discounted weights are rounded to five decimal places.

6. Reveal the new batch's annotations together. Repeat from step 3 through 2,000 labels. No image is labeled twice. Class votes change only the calculation of $p_t$. Use either raw $x_t$ or graph $z_t$ for $h_t$, then either the unit class vector above or $p_t=\arg\max_c h_t^\top s_c$. All four use $D_j$ and the same original distances. Every evaluation uses clean test labels.

#### Peer advantage and MaxHerding rank

For **peer advantage** pick two distinct neighbors $t,u$ uniformly from $N_j$. Compute $A_j$ as the fraction of ordered pairs where $x_t^\top x_j>x_t^\top x_u$, counting ties as half. Typical uses $A_j$. Fringe uses $1-A_j$. Only this target weight changes. ProbCover uses it from the start or after the usual first 100. MaxHerding keeps its own first 100. At each step, keep the parent's gain

$$G_{\mathrm{PC}}(i)=\sum_j \omega_j O_j\mathbf1[i\in B_j],\qquad
G_{\mathrm{MH}}(i)=\sum_j \omega_j[K_{ij}-b_j]_+,\qquad b_j=\max_{\ell\in S} K_{\ell j}.$$

Here $S$ includes images chosen earlier in this batch. MaxHerding uses the original full Gaussian kernel $K_{ij}=\exp(-\|x_i-x_j\|^2)$ and updates $b_j$ after every choice.

For **MaxHerding rank** compute $k_j=|\{i:K_{ij}>b_j\}|$ at the beginning of each subsequent batch. The probability that $|L|$ uniform draws with replacement include an improvement is $p_j=1-(1-k_j/N)^{|L|}$. Compare weights $p_j$, $1-p_j$ and $p_j/(1-b_j)$ (zero at $b_j=1$). The selections remain deterministic. These rules require no class labels during selection.

#### MLP check

Use the **same selected images and observed labels** twice. Cosine 1NN predicts the observed class of the most similar labeled image. The lab MLP is fit for 300 epochs. The checks use 400, 800 and 1,400 labels, 20% and 50% symmetric noise, and the fixed human annotations for CIFAR-100N. All comparisons use the original clean test set. A test-based radius sweep and one annotation draw per setting make these results exploratory.

---

### Shared votes · graph agreement

**Goal.** A single labeled image should represent a group of visually related images well. Ordinary ProbCover gives full credit whenever several balls cover the group in pieces. Shared votes gives more credit when one ball can represent the group together. Graph agreement discounts weak matches within a ball.

**Step 1. Build a ball for every potential center.** Start with an empty set of selected images $S$. Give each training image a unit feature vector $x_i$. Use the same training pool and radius $r$ as the paired ProbCover run. Define

$$A_{it}=\mathbf 1[\lVert x_i-x_t\rVert_2<r].$$

**Step 2. Split one vote per image.** For each target $j$, form $N_j$ from $j$ and its 13 nearest other training images. The list can extend outside the ball. Count how many lists contain image $t$. Divide its vote equally among those lists.

$$d_t=\sum_j\mathbf 1[t\in N_j],\qquad P_{tj}=\frac{\mathbf 1[t\in N_j]}{d_t}.$$

**Step 3. Estimate agreement without labels.** Draw a directed edge from each training image to its 13 neighbors, excluding itself. Call this matrix $R$. Let $G=R+R^\top$ and let $D$ be the diagonal matrix of its row sums. Take the eigenvectors with the $C$ largest eigenvalues of $D^{-1/2}GD^{-1/2}$, one column per known class in the dataset. Normalize each row to length one to get $z_i$. These are graph coordinates. No class labels enter this calculation.

$$a_{it}=\max(0,z_i^\top z_t).$$

For **Shared votes · no graph**, skip this whole step and use $a_{it}=1$.

**Step 4. Replace one affinity in the greedy selection rule.** In ProbCover the score of a candidate $i$ on a target $j$ is binary, $F_{ij}=A_{ij}$. With shared votes, each image $t$ inside the candidate's ball sends a fraction of its vote to group $j$.

$$F_{ij}=\sum_t A_{it}a_{it}P_{tj}.$$

This changes the similarity between a candidate and a target. It cannot generally be written as a single target weight $\omega_j$ multiplying the original ball. The outer greedy formula is the same as in MaxHerding.

**Step 5. Select the next image.** Start with $m_j=0$ for all targets. At each step, choose the image that adds the most credit over the best representative of each group so far.

$$i^*=\arg\max_{i\notin S}\sum_j\max(0,F_{ij}-m_j),\qquad
m_j\leftarrow \max(m_j,F_{i^*j}),\qquad S\leftarrow S\cup\{i^*\}.$$

Round affinities to five decimal places before choosing. Break ties by the earliest pool index. Update immediately after every choice. Every 100 selections obtain the labels, keep them all and evaluate using the original features. The labels affect classification only. The same order therefore applies to clean, synthetic and human labels.

**Small example.** Image $t$ appears in four groups. If $t$ falls inside the ball of $i$ and their graph agreement is 0.8, each group receives $0.8/4=0.20$. A second image within the ball gives the same group another 0.30. The total is 0.50. If the best labeled image already gave that group 0.35, this candidate earns just 0.15 there. Sum the gains across all groups to choose the next image.

**Why it can work.** With $a=1$, every image contributes one vote overall. Sum the credit when each contributor may choose its own best ball. This equals ordinary coverage. Requiring one best ball per group can only lower the sum. The difference is the cost of representing a group with separate centers. Adding agreement also lowers the credit for weak matches.

### What changes with mutual neighbors?

Keep the ball, graph coordinates and greedy rule above. **Change only who can share a vote.** Each image keeps itself on its list.

- The original sends a vote from $t$ to every group $j$ that lists $t$.
- **Mutual neighbors** also requires $t$ to list $j$. Write $H_{jt}=\mathbf 1[t\in N_j]$. The new fraction is

$$P_{tj}=\frac{H_{jt}H_{tj}}{\sum_l H_{lt}H_{tl}}.$$

For example, suppose $t$ appears on four lists including itself. It lists only one of those other images. Its two recipients now each receive half its vote. If the center’s graph agreement with $t$ is 0.8, each group gets 0.40 instead of 0.20. This can prevent a common image from voting for unrelated groups.

- **Outgoing** uses only $H_{tj}$ instead of the product. **Either direction** uses $\max(H_{jt},H_{tj})$. Normalize each row to sum to one. Each version also has a no-graph control with $a_{it}=1$.

### Extra comparison with Fermat ProbCover

[Fermat ProbCover](https://arxiv.org/abs/2611.13448) lets a ball reach another image through a path of short steps. We independently implemented the graph rule on the same data and at the same direct radius. For $p$ in 2, 3 and 5, give each edge within radius $r$ a cost equal to its length raised to $p$. A target lies in the new ball if the cheapest path from the candidate costs at most $r^p$.

$$A^{(p)}_{it}=\mathbf 1\left[\min_{\pi:i\to t}\sum_{(u,v)\in\pi}\lVert x_u-x_v\rVert_2^p \leq r^p\right].$$

For $r=0.65$ and $p=2$, two steps of length 0.40 cost $0.32$. This is below $0.65^2=0.4225$. Even a target 0.75 away can therefore be covered. The paper's graph excludes self edges. **+ self** includes the center itself as in the lab's ProbCover. These six checks use our chosen exponents and feature banks. Their best score at each budget is a deliberately strong comparison.

- **Path** replaces only $A$ in shared votes with $A^{(p)}$ including self. The peer lists and $z_i$ stay fixed.
- **Start** uses that path ball only to select the first 100 by ordinary greedy coverage. Initialize $m_j$ using those actual images and the original direct ball. From then on, use ProbCover, shared votes or graph agreement as named. Every label still counts toward the budget.

### Radius checks

**Matched comparisons.** Choose one fixed radius for the ProbCover reference per feature bank. The finer sweep found 0.625 for MoCo and 0.825 for ImageNet50 on clean test accuracy. The previous original methods keep their own radii. The updated comparison counts a win only when the candidate beats both the old and new ProbCover runs, MaxHerding and full-pool U-Herding at that budget. The stronger column adds NPC and the authors’ U-Herding where measured. Treat the test-selected radii as exploratory.

**Several radii.** Keep the same greedy rule and replace the binary ball by the fraction of radii that include each image.

$$\bar A_{it}=\frac1{|R|}\sum_{r\in R}\mathbf 1[\lVert x_i-x_t\rVert_2<r].$$

The seven radii range from 0.55 through 0.70 on CIFAR-100 and 0.775 through 0.925 on ImageNet50, spaced by 0.025. The three-radius control uses the middle three. For example, at distance 0.61 on CIFAR-100, the four radii from 0.625 through 0.70 count. The score is $4/7$. Use this directly in the outer greedy formula or in place of $A$ inside either shared-vote variant. For unshared balls the nearest center attains the maximum at every radius, so the greedy gain equals average additional coverage over the radii.

**Validation radius.** Fix one radius for each selector using the highest mean clean validation 1NN accuracy over the 14 budgets. Pair with the identical radius for ordinary ProbCover. Keep the same choice for all noisy conditions. The held-out validation labels are outside the active budget. This diagnostic measures sensitivity to tuning.

**Number of peers.** Change the number of other images in the vote-sharing list to 0, 3 or 39. Keep 13 in the graph-agreement step. Zero gives each image its own vote without sharing.

**Self-credit.** A center can always represent itself. To test how much this matters, either zero $F_{ii}$ after sharing to exclude the center as a target or zero $A_{ii}$ before sharing to remove its vote from every group. With plain ProbCover they coincide.

### Weight-only checks in Matched radii · random alternatives

Keep the original first 100 and each parent's original score. Let $n$ be the training pool size, $m$ the current label count at the start of each batch and $p_j=|B_j|/n$. Imagine $m$ alternative centers drawn uniformly with replacement. A given center can cover target $j$ with probability $p_j$. The number of alternatives reaching it is $X_j\sim\mathrm{Binomial}(m,p_j)$.

**Expected share** splits one unit of credit among a new representative and those alternatives.

$$\omega_j=\mathbb E\frac1{1+X_j}=\frac{1-(1-p_j)^{m+1}}{(m+1)p_j}.$$

**Random miss** uses $(1-p_j)^m$. **Random hit** uses $1-(1-p_j)^m$. The random centers are a calculation only. The real candidates are always chosen greedily. For example, when $m=1$ and $p_j=0.2$, the expected share is $0.8+0.2/2=0.9$.

### Weight-only checks in Matched radii

**Discount each path** uses the ordinary ProbCover or MaxHerding score. Begin with that method's original 100 selected images. At every subsequent choice, count how many selected centers can reach target $j$ in the $p=5$ path ball. Call this number $c_j$. Change only the target weight to $\omega_j=1/(1+c_j)$. **Discount once** uses $\omega_j=1$ for untouched targets and $1/2$ otherwise. Update after each selection, even inside a batch. For example, a target reached by three centers has weight $1/4$ under the first rule and $1/2$ under the second.

### Controls in Five-bank comparison and Matched radii

- **Shared votes** and **Graph agreement · after 100** use ProbCover for the first 100 images and then the corresponding rule above. **Normalized · from zero** divides the no-graph affinity by $\sum_t P_{tj}$.
- **Graph agreement · target** multiplies the no-graph score by $a_{ij}$ after sharing. **Graph agreement · neighbors** weights a target by the mean agreement with its 13 peers.
- **Nearest owner** starts with ProbCover's first 100. Let $s_j$ be the nearest selected image to $j$ in the original features. If $i$ is strictly closer, count $F_{ij}-F_{s_jj}$, including losses. Otherwise count zero. Update owners after every selection. This tests whether a target should receive the score of its actual nearest image. The same change applies to the normalized, shared plus direct and graph variants.
- **Graph proxy** uses the signed dot product $z_i^\top z_j$ directly in this nearest-owner rule. Its controls exclude the self term, add the binary ball to the dot product or multiply by that ball. These variants retain the first 100.
- **Incoming votes** changes only $\omega_j$. Each training image $t$ chooses a representative uniformly from $V_t$, either its ProbCover ball or $N_t$. Its expected contribution gives $\omega_j=\sum_{t:j\in V_t}1/|V_t|$. Multiply the original marginal gain for target $j$ by this value. Plain ProbCover and shared votes without graph agreement start at zero. The MaxHerding control shares its original first 100. All three keep the weights fixed.

### Closer only · disagreement

A closer image can change a nearest-neighbor prediction. A farther image cannot. **The first 100 images are identical to ProbCover.** After that we change two things.

1. **Give a target more votes when nearby predictions disagree with its nearest observed label.** Compute one normalized class mean per observed class. Predict the class of each training image by its nearest mean. Count how many of the target’s 13 nearest other images predict a class different from that nearest label. Call the count $d_j$.
2. **Count those votes only for candidates closer than the nearest labeled image.** Keep the original radius. In each batch greedily select the candidate with the most remaining votes, then remove exactly the votes it received. If all remaining scores are zero, give each remaining eligible target one vote. After 100 selections, reveal their labels and recompute. Train or evaluate on all labeled images.

For example, a target’s nearest labeled image is a cat at distance 0.40. Ten neighbors predict dog and three predict cat. Its vote is 10. At radius 0.65, a candidate at 0.55 gets zero and one at 0.32 gets 10. We never see either candidate’s label while making this choice.

The detailed steps and formula below start with the original ball. The section **Which image can become the new nearest neighbor?** gives the precise eligibility test.

### Closer votes · repeated pairs

**What is being tested?** If two labels frequently appear next to one another, another label from that area might reproduce the same disagreement. Test this idea with every labeled image kept and the same cosine 1NN classifier.

1. **Start with ProbCover.** Normalize training features and find each target's 13 nearest other training images. A ball contains images within distance 0.65 on CIFAR-100 BYOL or SimCLR and 0.85 on ImageNet50 BYOL. Greedily pick the image whose ball covers the most uncovered targets. Mark them covered. Repeat until 100 images are chosen, then reveal their labels. Ordinary ProbCover continues this process throughout and never gives an already covered image another vote.
2. **Closer disagreement changes eligibility and votes.** At each batch boundary let $L$ contain the labeled images. For each observed class, normalize the sum of its unit features. Assign every target $t$ the class $h_t$ of its most similar class vector. For target $j$, let $a_j$ be the observed label of its closest image in $L$. Give one vote to each of its 13 neighbors whose predicted class disagrees with $a_j$.

$$D_j=\sum_{t\in N_{13}(j)}\mathbf 1[h_t\ne a_j].$$

3. **Repeat discount changes only that weight.** Join each labeled image to its nearest other labeled image. Count each unordered image pair once. Ignore same-class pairs. Let $n_{ab}$ count edges with labels $a,b$ and $n_a=\sum_b n_{ab}$. The fraction of other conflicts involving $a$ that also involve $b$, after excluding one such edge, is

$$r_{ab}=\frac{\max(0,n_{ab}-1)}{\max(1,n_a-1)}.$$

Let $C_j$ be one when a labeled image is inside the target's ball and zero otherwise. Closer disagreement uses $\omega_j=D_j$. Repeat discount uses

$$\omega_j=\sum_{t\in N_{13}(j)}\mathbf 1[h_t\ne a_j](1-C_jr_{a_jh_t}).$$

For example, suppose three of four conflicts involving cat are with dog. Then $r_{\mathrm{cat,dog}}=2/3$. For a covered target with nearest label cat, six dog votes and seven cat votes give weight 2 instead of 6. Outside all labeled balls the same target still has weight 6.

4. **Both methods select the next 100 in the same way.** Set $T$ to all unlabeled targets. Pick the remaining candidate maximizing

$$\sum_{j\in T}\omega_j\mathbf 1[d(i,j)<r]\mathbf 1[d(i,j)<\min_{s\in L}d(s,j)].$$

Remove its eligible targets from $T$ for this batch. If all scores reach zero, give one vote to every remaining target. Keep previous distances and weights fixed until the next batch. Reveal the 100 new labels together and repeat. No image is labeled twice.
5. **Evaluate.** Every 100 labels, use the nearest labeled training image to classify each clean test image. On repeated draws choose the strongest control within each draw and budget, then average paired differences before counting wins. The seven-radius comparison gives ProbCover the best measured radius in hindsight. Synthetic rates and fixed human annotations stay separate.

The idea of measuring local label co-occurrences is related to [Zhu, Song and Liu](https://proceedings.mlr.press/v139/zhu21e.html). Here the measured frequency only discounts target votes. No corruption matrix is supplied or fitted.

### Closer votes · five feature banks

**Step 1.** Normalize the image features. Find the 13 nearest other training images $N_j$ of each target $j$. Pick the first 100 images by ordinary ProbCover. The fixed radii in this study are 0.600 for CIFAR BYOL, 0.650 for SimCLR and Barlow Twins, 0.625 for MoCo and 0.825 for ImageNet50. These came from the clean test sweep. All noise conditions use the same radius per bank.

**Step 2.** Let $L$ be the currently labeled images. Add their unit feature vectors by observed class and normalize each nonempty sum. Assign each training image the class $h_k$ whose normalized sum has the largest dot product with it. For target $j$, let $a_j$ be its nearest labeled image’s observed class. Compute

$$q_j=\frac1{13}\sum_{k\in N_j} \mathbf1[h_k=a_j],\qquad u_j=1-q_j.$$

**Step 3.** A candidate $i$ gets credit for target $j$ if it is in the target's ball $B_j$ and strictly closer than its current nearest labeled image. Choose the highest-scoring unlabeled candidate, remove its credited targets from $T$ and repeat 100 times.

$$S(i)=\sum_{j\in T}\omega_j\mathbf1[i\in B_j]\mathbf1[d(i,j)<\min_{l\in L}d(l,j)].$$

At first, $T$ contains the unlabeled images. If all scores vanish, use one vote per remaining target. Break ties by pool order. Keep $L$ fixed until the batch is complete, then get the 100 labels, restore targets and repeat from Step 2. **Every acquired label stays in the 1NN classifier.** Only the NPC comparison uses AUM to retain labels.

| Variant | Weight $\omega_j$ | Which images belong to $B_j$? |
|---|---|---|
| Disagreement | $u_j$ | Original radius |
| Reliability | $\max(0,p-q_j)$ | Original radius |
| Smoothed votes | $(u_j+\sum_{t\in N_j}u_t)/14$ | Original radius |
| Expanded ball | $u_j$ | Original ball plus $N_j$ |
| 13 peers only | $u_j$ | $N_j$ and $j$ itself |

**Reliability.** Among labeled images, let $a$ be the fraction whose closest other labeled image has the same observed label. For $C$ classes, estimate $p=(1+\sqrt{\max(0,(C-1)(Ca-1))})/C$. This assumes same-class pairs with independent symmetric label noise. Different true classes can make this estimate too low. The method never sees the true noise rate.

**Example.** If three of the 13 predictions agree, disagreement is $10/13$. With $p=0.8$ the reliability vote is $0.8-3/13$. If the other 13 targets together have disagreement 7, the smoothed vote is $(10/13+7)/14$. These weights change which images get labeled.

### Closer votes → MaxHerding

Start with the 100 images chosen by ordinary MaxHerding. After each batch compute $D_j=13u_j$, the number of peer predictions disagreeing with the nearest labeled class from Step 2 above. Compute the largest similarity to a labeled image at batch start, $C_j=\max_{l\in L}K_{lj}$, and the remaining gap $G_j=1-C_j$.

For each of 100 selections take the eligible image with the largest score. Here $P$ contains this batch's choices so far. Start $P$ empty and add the winner immediately. Keep the target weights fixed until the new 100 labels arrive.

$$K_{ij}=\exp(-\|x_i-x_j\|^2),\qquad S(i)=\sum_j\omega_j\max\big(0,K_{ij}-\max_{l\in L\cup P}K_{lj}\big).$$

| Method | Target weight |
|---|---|
| MaxHerding | $1$ |
| Disagreement | $D_j$ |
| Inverse gap | $1/G_j$ |
| Relative votes | $D_j/G_j$ |

A zero gap gives zero possible improvement, so use weight zero for that target in the last two variants. Suppose one target has 8 votes and is already 0.90 covered. An image that reaches 0.95 closes half of the remaining 0.10. It earns 4 relative votes. This changes only the target weight in MaxHerding. No label is rejected.

**Closer votes → ProbCover** also tests $D_j/G_j$ and $D_jG_j$ in the binary closer rule. They keep the original ball and change only the target weight. For these variants, $C_j$ uses the same Gaussian distances to the labels that ProbCover has collected so far.

**Closer votes → MLP check** shows the same labeled sets with two evaluation methods. Here the selectors are matched ProbCover, MaxHerding, full-pool U-Herding, closer disagreement and smoothed votes. The last two are ProbCover variants. Each classifier uses every observed label.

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

### Predicted change in 1NN accuracy

**Motivation.** A closer image may fix one prediction and spoil another. Count both effects. Keep the original ProbCover radius, the first 100 images, and every label.

1. As in the disagreement rule, predict a class $p_i$ for every image using the normalized means of labeled features. For each target $j$, count how many of its 13 neighbors predict class $c$. Call this $v_j(c)$. Keep these predictions fixed through the batch.
2. Find the closest representative for each target. Start from all previously labeled images. Write $a_j$ for its observed class, $r_j$ for its distance, and $O_j=1$ if its distance is outside the usual ball.
3. For every available image $i$, sum the following changes **only over targets in its ball that are strictly closer to it than their current representative**.

$$S(i)=\sum_{j:\,d(i,j)<\min(\delta,r_j)}\big[v_j(p_i)-v_j(a_j)+bO_j\big].$$

4. Pick the largest sum. Change the representative of each affected target to $i$ with **provisional** class $p_i$. Update $r_j$ and set $O_j=0$ for each affected target. A still closer image can win that same target again. Repeat until the batch contains 100.
5. Get the ordinary labels for the batch. Replace its provisional labels with the observed ones, recompute from step 1 and repeat. The evaluation uses exactly the same raw features as the controls.

If 10 neighbors predict dog and 3 cat, replacing a cat by a predicted dog is worth $10-3=7$. Replacing a dog by a predicted cat costs 7. The optional coverage term adds 13 for the first image to cover the target.

| Variant | Class prototypes | $b$ |
|---|---|---:|
| Predicted change · raw | Original unit features | 0 |
| Predicted change · raw + coverage | Original unit features | 13 |
| Predicted change · local | Local covariance features | 0 |
| Predicted change · local + coverage | Local covariance features | 13 |

Only the provisional class predictions use the local transform. Neighbors, radius, distances and evaluation stay fixed. A prediction can be wrong. This score measures changes in estimated agreement, not measured accuracy.

### Local rank in a ProbCover ball

**Motivation.** Distance 0.4 may be very close in one part of the feature space and ordinary elsewhere. Compare a candidate with the other images around each target. Start with the parent's first 100 images. For $i$ inside $j$'s ball, compute

$$P_{ij}=\frac{\#\{t\in B_j:d(t,j)\ge d(i,j)\}}{|B_j|},\qquad
t_j=\frac{1}{|B_j|}\sum_{i\in B_j}(P_{ji}-P_{ij}).$$

Set $P_{ij}=0$ outside. The ball includes the center. If its distances are 0, 0.2, 0.4 and 0.5, the image at 0.4 scores $2/4$. Positive $t_j$ means $j$ tends to rank closer in its neighbors’ balls than they do in its own. Use the original greedy sum of improvements with these fixed values through all budgets.

| Variant | Affinity | Weight |
|---|---|---|
| ProbCover · central vote | Binary ball $A$ | $1+t_j$ |
| ProbCover · edge vote | Binary ball $A$ | $1-t_j$ |
| MaxHerding · central vote | Full Gaussian $K$ | $1+t_j$ |
| MaxHerding · edge vote | Full Gaussian $K$ | $1-t_j$ |
| Local rank · rank only | $P$ | 1 |
| Local rank · rank + ball | $A+P$ | 1 |
| Local rank · Gaussian in ball | $A_{ij}K_{ij}$ | 1 |

The last three variants share ProbCover’s first 100 images. Only their affinity changes. No labels enter the local rank.

### 1NN changes near the target

**Motivation.** If replacing a target with a nearby image changes the 1NN prediction, another label may help that region. Use only the labeled images from completed batches. Let $s(j)$ be the nearest such image and $a_j$ its label. Let $u_j$ be the fraction of 13 nearest other training images $t$ with $a_t\ne a_j$. Define $h_j$ the same way but count $s(t)\ne s(j)$, and $d_j$ as the distance to $s(j)$. For example if three peers choose another label, $u_j=3/13$. More peers may choose a different image with the same label.

| Binary ball parent | Full Gaussian parent | Weight |
|---|---|---|
| ProbCover · 1NN changes | MaxHerding · 1NN changes | $u_j$ |
| ProbCover · 1NN changes + base | MaxHerding · 1NN changes + base | $1+u_j$ |
| ProbCover · nearest image changes | MaxHerding · nearest image changes | $h_j$ |
| ProbCover · squared distance | MaxHerding · squared distance | $d_j^2$ |
| ProbCover · distance beyond radius | MaxHerding · distance beyond radius | $[d_j^2-\delta^2]_+$ |

Use one vote at the start. Recompute weights after every 100 labels, keep them fixed within a batch and update ordinary coverage after each selection. The final row uses the same radius for both parents to test whether points just outside a covered ball deserve fewer votes. Count-based votes are scaled by 13, which leaves their ordering unchanged.

### Who predicts the 13 neighbors’ classes?

Change only the provisional class prediction in **Closer only · disagreement**. The 13 neighbors, closest labeled representative, radius and final classifier still use the same raw features.

* **Closer only · local prototypes** uses the normalized local covariance features for the provisional means and cosine scores. This downweights directions in which close images tend to differ. Compute the mean residual covariance $D$ from each image minus its 13-neighbor mean. Center each original unit feature, apply $D^{-1/4}$ and normalize again. Floor eigenvalues at one millionth of their mean.
* **Closer only · omit nearest** checks whether a neighbor is simply copying the label it should help assess. For peer $t$, let $s$ be its nearest labeled image. Subtract $x_s$ from its class sum before normalizing that one class prototype. Keep the others unchanged. Exclude a class left empty. If there is only one labeled image use the original prediction. For example, if the two dog images are 2 and 8 and 2 is closest, only image 8 represents dogs when classifying that peer.

In either case, count disagreements and use the same closer-only vote. Each peer is predicted once per batch. Every observed label remains available during evaluation.

### Protecting coverage in undisputed regions

The plain closer rule can overlook an area if the old label and every peer agree, even when their closest labeled image is far away. Preserve the exact same first 100 selections and closer-image test. At the beginning of a batch, let $O_j=1$ if the target lies outside the balls of all labeled images. Let $u_j$ be the fraction of its 13 peers predicting a different class from the closest labeled image.

| Variant | Target weight |
|---|---|
| Closer only · disagreement | $u_j$ |
| Closer only · coverage first | $O_j+(1-O_j)u_j$ |
| Closer only · add coverage | $O_j+u_j$ |

For an uncovered target with $u_j=4/13$, the three votes are $4/13$, $1$ and $17/13$. For a target already covered in an earlier batch they are all $4/13$. A target only votes once in the current batch. Multiplying all votes by 13 allows integer scoring.

### Matched radii · shared votes

Start with plain ProbCover at radius 0.60 on CIFAR-100 BYOL, 0.65 on CIFAR-100 SimCLR and 0.85 on ImageNet50 BYOL. Earlier work selected these radii on the clean test set. Take its first 100 images. **Change only how a candidate gets credit for covering nearby images.**

1. Let $B_i$ be the training images within the radius of candidate $i$. Define $A_{ij}=1$ if $j$ belongs to $B_i$, zero elsewhere. Plain ProbCover gives each such image one vote.
2. Let $N_j$ contain target $j$ and its 13 nearest other images. Count $d_t$, the number of these neighborhoods containing image $t$. Each covered image $t$ splits a single vote evenly between these $d_t$ targets.
3. Compute the credit from candidate $i$ to target $j$. Every row still sums to the number of images covered by the candidate.

$$F_{ij}=\sum_{t\in B_i\cap N_j}\frac{1}{d_t},\quad \sum_jF_{ij}=|B_i|.$$

4. Let $S$ include labeled images and those chosen in the current batch. Set $K=F$, $\omega_j=1$ and choose the candidate with the largest total **increase** in credit. This is the same greedy calculation as MaxHerding. Using $K=A$ instead recovers ProbCover.

$$i^*=\arg\max_{i\notin S}\sum_j\omega_j\max\left(0,K_{ij}-\max_{s\in S}K_{sj}\right).$$

5. Add the winner to $S$ immediately. After 100 choices get the batch's labels. Keep all labels. Evaluate with the same raw-feature cosine 1NN or the same 300-epoch MLP in both arms. Repeat. All shared-vote selections depend only on training features, so we use the same order for each noise setting.

**Example.** One image inside a ball belongs to two neighborhoods. It sends ½ vote to each. A second belongs to three, including one of those two, and sends ⅓ to each. Together they send ⅚ to the shared target. If its previous best was ½, the increase for this target is ⅓. The goal is to reward coverage across nearby regions without crediting the same target twice.

**Why this can help.** Let $U_j$ be all the credit from the covered images in $N_j$, counting each image once. Let $M_j$ be the most credit from a single selected center. Then $M_j\le U_j$ and the sum of $U_j$ is exactly the number of images covered. This gives the identity

$$\sum_j M_j = |\bigcup_{i\in S} B_i| - \sum_j(U_j-M_j).$$

For two neighborhood contributors worth ½ each, separate centers may cover one each. Plain coverage counts both and the shared score for this neighborhood is ½. A single ball covering both raises that neighborhood's score to 1. This can help when nearby images share a class. It can hurt near class boundaries. The identity uses unrounded credit.

For alternatives, define $W_j=\sum_{t\in N_j}1/d_t$ and $V_j=\max_i F_{ij}$. The first counts the total possible votes. The second is what the best single ball actually covers. Set $C_j=\max_{s\in S}F_{sj}$ and $O_t=1$ for images outside all selected balls, zero otherwise. Let $R_j=\sum_{t\in N_j}O_t/d_t$.

| Variant | Credit $K_{ij}$ | Weight $\omega_j$ | Question |
|---|---|---|---|
| Shared votes | $F_{ij}$ | $1$ | Can nearby targets share a vote? |
| Shared + direct | $F_{ij}+A_{ij}$ | $1$ | Should the original image have a direct vote too? |
| Shared · square root | $F_{ij}$ | $1/\sqrt{W_j}$ | Does partial normalization help? |
| Shared · normalized | $F_{ij}$ | $1/W_j$ | Should all targets have equal possible credit? |
| Shared · capped | $\min(F_{ij},1)$ | $1$ | Should a target ever get more than one vote? |
| Shared · uncovered only | $F_{ij}$ | $O_j$ | Stop voting when the target itself is covered? |
| Shared · fraction left | $F_{ij}$ | $R_j/W_j$ | What fraction of the local vote is still uncovered? |
| ProbCover · fraction left | $A_{ij}$ | $R_j/W_j$ | Does this weight alone improve ProbCover? |
| ProbCover or MaxHerding · best local coverage | Original parent | $1-C_j/V_j$ | Has the best available ball been found? |
| ProbCover or MaxHerding · full local coverage | Original parent | $\max(0,1-C_j/W_j)$ | How much could be missing even with the best ball? |

Each MaxHerding variant starts from that method’s original 100 labels and uses its original full Gaussian, $K_{ij}=\exp(-\lVert x_i-x_j\rVert^2)$. Every weight above is updated after each choice. We store shared credits to five decimal places before comparing gains, with ties decided in pool order.

### Matched radii · first-hit weights

These two alternatives start with the same plain ProbCover labels and use its original binary balls. Only the target weights change. A path asks what class we would find by moving through similar training images. This idea draws on [graph-based active learning by Zhu, Lafferty and Ghahramani](https://pages.cs.wisc.edu/~jerryzhu/pub/zglactive.pdf).

1. At each batch boundary, assign a labeled image a vector with one at its observed class and zeros elsewhere. Every unlabeled vector starts at zero.
2. Repeat 13 times. Each unlabeled image takes the average of its 13 closest other images' vectors from the previous step. Keep labeled vectors fixed. The entry for class $c$ is the probability of first encountering a labeled image of class $c$ in at most 13 moves.
3. Divide each vector by its sum to get $p_j(c)$ conditional on reaching any label. Let $a_j$ be the nearest labeled image's class. **First-hit disagreement** uses $1-p_j(a_j)$. **First-hit rival** uses $\max_c p_j(c)-p_j(a_j)$. Give one vote if the path cannot reach a label. If all available scores vanish, use plain coverage.
4. Use these weights throughout the next batch of 100. Newly selected images cover their balls immediately. Only revealed labels become sources for the next round. The readout is the original 1NN. The screen covers clean and fixed human labels.

### Region votes and two plausible labels

All seven variants below change only the weight in **Closer only · disagreement**. Start with the same ProbCover first 100. Use radius 0.65 for the CIFAR banks and 0.85 for ImageNet50. Form class means using the currently labeled examples. Keep the same strictly-closer rule, greedy single claim per target in each batch and all labels for the classifier.

1. For target $j$, take the nearest labeled image $i$ and its observed class $a$. Its region $C_i$ is every training image whose closest labeled image is also $i$.
2. Classify all training images provisionally by the closest unit class mean. For each class $c$, let $q_i(c)$ be its share of these predictions in $C_i$. Let $r_i=\max_c q_i(c)-q_i(a)$. Use these predictions only to decide which new images to label.
3. Look at the 13 nearest other images to $j$. Let $d_j$ be the fraction for which $a$ is not the first choice. Let $e_j$ be the fraction for which $a$ is outside the first **two** choices. Set $O_j=1$ when the target is outside all previous labeled balls. Otherwise $O_j=0$.
4. Pick one weight, fixed for this 100-image batch. Reveal labels only after all 100 choices.

| Weight | Vote | Motivation |
|---|---|---|
| Original disagreement | $d_j$ | Ask where nearby predictions contradict the label. |
| Whole region | $1-q_i(a)$ | Check whether the same label is disputed throughout the region. |
| Region and local | $d_j(1-q_i(a))$ | Require disagreement at both scales. |
| Region rival | $r_i$ | Favor evidence for one alternative. |
| Region fallback | $d_j$ if $r_i>0$, else $O_j$ | Use ordinary coverage when the region supports its current label. |
| Two plausible labels | $e_j$ | Competing labels can both be common under asymmetric noise. |
| Two plausible labels + coverage | $O_j+(1-O_j)e_j$ | Keep one full vote for every uncovered target. |
| Half credit for runner-up | $(d_j+e_j)/2$ | A runner-up disagreement counts half as much. |

Suppose the current class is cat. Three peers put cat first, six put cat second and four rank it lower. The original vote is 10/13, the two-label vote is 4/13 and half credit gives 7/13. If 70% of the full region predicts cat, its disagreement is 0.30. The joint vote is 3/13. No hidden noise rate is used.
