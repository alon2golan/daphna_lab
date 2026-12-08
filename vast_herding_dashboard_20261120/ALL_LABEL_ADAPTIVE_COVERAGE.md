## One shared MaxHerding selector

Each candidate changes one number per *target image* $j$, its weight $\omega_j$. Suppose $i$ is an image we could buy. Normalize each frozen BYOL embedding $z$ to unit length and define $K(j,i)=\exp(-\lVert z_j-z_i\rVert^2)$. Let $c_j$ be the largest similarity of target $j$ to a labeled image or an image already chosen for this batch. Initialize $c_j=0$ when there are no labeled images.

$$
i^*=\arg\max_{i\text{ available}} \sum_j \omega_j\max\{0,K(j,i)-c_j\}.
$$

### Radius density

Before any labels are labeled, count the other eligible images within Euclidean distance 0.65 of target $j$ on the unit embeddings. Include $j$ once to obtain $d_j$. The two arms use $\omega_j=d_j$ and $\omega_j=\sqrt{d_j}$. A target with eight neighbors gets weight 9 or 3, respectively. The radius comes from the released ProbCover geometry. Both arms still select images for labeling using the Gaussian MaxHerding score above. After the shared first 100 labeled images these weights stay fixed.

**A small example.** Suppose candidate A improves Gaussian coverage by 0.3 for each of two targets whose radius counts are both 1. Candidate B improves one target by 0.4, and that target's count is 9. MaxHerding chooses A ($0.6>0.4$). Square-root radius weighting chooses B ($0.4\sqrt9=1.2>0.6$). The nine neighbors change the target's weight. They do not each contribute a separate Gaussian gain in this calculation.

### Stop weighting a target after a nearby image has been labeled

At the start of a batch set $o_j=1$ when no labeled image is within radius 0.65 of target $j$, and zero otherwise. This changes a *target weight*. Any still-available candidate may improve Gaussian coverage of open targets. Freeze the weights through the batch and update the Gaussian coverage after each pick. If every target is closed, use the underlying ungated weights.

| Starting weight | Without radius gate | With radius gate |
|---|---|---|
| Uniform | MaxHerding, $1$ | Open targets, $o_j$ |
| Square-root count | $\sqrt{d_j}$ | Square-root count on open targets, $o_j\sqrt{d_j}$ |

### Fit Gaussian gains to plain ProbCover

Use the regular first 100 MaxHerding labeled images. At the beginning of every later batch, let $x_{ij}=\max(0,K(i,j)-c_j)$ be candidate $i$’s Gaussian improvement for target $j$. Let $y_{ij}=1$ if the target is still uncovered and $i$ lies within radius 0.65 of $j$, and zero otherwise. For each target compute

$$\omega_j=\frac{\sum_{i\text{ available}} x_{ij}y_{ij}}{\sum_{i\text{ available}} x_{ij}^2}.$$

Set the weight to zero when its denominator is zero. If every target gets zero, use unit weights for the batch. This is the slope that minimizes the squared difference between the Gaussian predictions $\omega_j x_{ij}$ and ProbCover’s binary gains $y_{ij}$ at that target. For gains $(0.4,0.2)$ and binary outcomes $(1,0)$, the fitted weight is $0.4/(0.4^2+0.2^2)=2$. Keep these weights fixed for 100 picks while updating the Gaussian coverage each time. Plain ProbCover directly uses the binary gains, with its own original first batch; compare it separately at each matched setting.

### Predict the benefit of better coverage

For each labeled image, find its nearest *other* labeled image, resolving a tie in labeling order. Record that Gaussian similarity and whether the two observed labels agree (1 or 0). Rescale similarities to $x\in[0,1]$ using their observed minimum and maximum. Clip new values to that interval and use $1/2$ if the range is zero. Fit a least-squares agreement curve $p(x)=a+\ell(x-x^2/2)+r x^2/2$ with $\ell,r\ge0$ and free intercept $a$.

For target $j$, rescale its current best similarity to a labeled image to obtain $x_j$. Set $\omega_j=p'(x_j)=(1-x_j)\ell+x_jr$. A small improvement in similarity then has approximate value “slope times improvement.” If $\ell=0.2$ and $r=0.8$, the target at $x=0.25$ receives 0.35 and the target at $x=0.75$ receives 0.65. A constant positive slope recovers ordinary MaxHerding. Use unit weights if all slopes vanish. The label-independent ablation fixes $\ell=0,r=1$.

With independent symmetric errors of rate $e$ among $C$ classes, observed agreement for a fixed pair equals $\lambda^2$ times true agreement plus $(1-\lambda^2)/C$, where $\lambda=1-Ce/(C-1)$. The fitted intercept can absorb the shift, and a common positive slope multiplier leaves the selected image unchanged. This argument concerns population agreement conditional on a fixed pair distribution. The empirical study checks adaptively acquired labels and also tests asymmetric and human noise. The initial neural screen uses five budgets; 1NN is evaluated at every budget.

### Cluster balance

Before any labels are labeled, divide the 45,000 eligible unit embeddings into $G=100$ clusters by spherical k-means. Let $n_g$ count all images in cluster $g$. At each later batch, let $m$ be the number of images already bought and $l_g$ the number of those labeled images in $g$. With one starting count per cluster, its labeled share is $q_g=(l_g+1)/(m+G)$. For each target $j$ in $g$, set

$$
\omega_j=\pi_g/q_g.
$$

One arm sets the desired share to the cluster's fraction of the pool, $\pi_g=n_g/45{,}000$. The other sets $\pi_g=1/G$. A cluster with a labeled share of 1% and a population share of 2% receives weight 2 under the population rule and 1 under the equal-share rule. The fixed inverse-size control assigns $\omega_j=N/(G n_g)$ to each target in $g$. This gives each cluster equal total target mass and stays fixed after the shared first batch. The cluster-share and radius-density weights depend only on geometry and labeled indices. Each of these rules shares one labeling sequence across all ten annotation conditions. Its evaluators receive the observed labels from each condition.

### Reduce average predictive variance

Consider a linear ridge model with unit regularization. For the first arm, use each image's unit BYOL embedding $\phi_i=z_i$. For the second, $\phi_i$ is the mean of its 13 nearest *other* eligible unit embeddings. Keep the mean at its original length. Both arms retain the original $K(j,i)$ in the selector.

Using the already labeled indices $L$ and all $N$ eligible images, form

$$
A=I+\sum_{i\in L}\phi_i\phi_i^\top,\qquad M=\tfrac1N\sum_i\phi_i\phi_i^\top.
$$

The average prediction variance with this linear model is proportional to $\operatorname{tr}(M A^{-1})$. A label at target $j$ would add one observation, changing $A$ to $A+\phi_j\phi_j^\top$. Give that target the resulting reduction in average variance as its coverage weight:

$$
\omega_j=\frac{\phi_j^\top A^{-1} M A^{-1}\phi_j}{1+\phi_j^\top A^{-1}\phi_j}.
$$

Recompute these weights before each batch. The hypothesized benefit is choosing centers that cover many targets whose features would fill gaps in the labeled set. This is classical V-optimal design used as a *target weight* inside MaxHerding. The measured neural classifier and 1NN still train on the original features and all annotations. [Transductive experimental design](https://www.dbs.ifi.lmu.de/~tresp/papers/icml2006_actv.pdf)

### Count uncovered neighbors

1. **Start with published MaxHerding.** Use unit-length BYOL features, Gaussian similarity $K$, and the same first 100 labeled images. Plain MaxHerding uses $\omega_j=1$ for every pool image $j$.
2. **Change the target weight.** Make $B(j)$ the set of pool images at distance strictly less than 0.65 from $j$, including $j$. A pool image $t$ is uncovered if none of its neighbors is labeled. Give $j$ one vote for each uncovered neighbor, $H_j=\sum_{t\in B(j)}\mathbf1[B(t)\cap L=\varnothing]$, where $L$ is the labeled set. Use $\omega_j=H_j$. If all counts are zero, use unit weights. These counts use image locations alone.
3. To pick the next image to label $i$, calculate its positive improvement $\max(0,K(j,i)-c_j)$ at every target $j$. Multiply each improvement by its target weight, add them, and choose the image with the highest total. Update $c_j$ immediately after each choice. Keep the weights fixed for all 100 choices in this batch.
4. Reveal the standard annotations of the 100 selected images. Train the same classifier on every labeled image. Recalculate $H$ for the next batch and repeat to 2,000 labels.

**Example.** Candidate A improves one target by 0.25. That target has four uncovered neighbors. Candidate B improves two targets by 0.35 each, and each has one uncovered neighbor. Plain MaxHerding buys B because $0.70>0.25$. Hard support buys A because $4\times0.25=1.00>0.70$.

Swapping the sums gives $\sum_{t\text{ uncovered}}\sum_{j\in B(t)}\max(0,K(j,i)-c_j)$: each uncovered image gives one vote to each neighbor, and a labeled image earns each vote times its improvement in Gaussian similarity to that neighbor. Holding these nonnegative votes fixed within the batch gives weighted MaxHerding’s usual diminishing returns in the coverage score.

### Choose a radius from the label budget

1. Buy the same first 100 images with plain MaxHerding. Let $N$ be the number of eligible training images and $m$ the number already bought.
2. **Choose how many neighbors each target should have.** The adaptive arm aims for $N/m$ neighbors per target on average. Choose the Gaussian similarity cutoff at the $\operatorname{round}(N^2/m)$-th largest entry in the full pool matrix. Include self-pairs and ties at the cutoff. The matched control uses one fixed cutoff for all 19 batches, based on the average of those 19 target edge counts.
3. Mark a target open if its neighborhood contains zero labeled images. For every image $j$, count open neighbors $H_j=\sum_{t\in B(j)}\mathbf1[B(t)\cap L=\varnothing]$. Use $H_j$ as its weight, with unit weights if all counts are zero. Freeze the weights for 100 picks.
4. Each pick maximizes the usual Gaussian gain $\sum_j H_j\max(0,K(i,j)-c_j)$. Update $c_j$ after each selection. Buy the ordinary annotations and evaluate all labeled images with the unchanged classifier or cosine 1NN.

For example, with 1,000 images and 20 labeled images, the adaptive rule seeks 50 neighbors per target. With 100 labeled images, it seeks 10. Under uniformly chosen labeled images the expected number of labeled neighbors is $(m/N)(N/m)=1$. Active labeled images can cover neighborhoods unevenly. The outer Gaussian kernel stays the same in both arms.

### Give every image the same number of representatives

1. Start with the same original 100 MaxHerding labeled images and Gaussian kernel. Its original radius graph averages $870{,}672/45{,}000=19.35$ representatives per image. Round to $k=19$.
2. **Change only the neighbor lists.** In the local arm, $N(t)$ contains target $t$ and its 18 nearest other images. In the global control, keep every self-link and the most similar unordered pairs pool-wide until there are exactly $19N$ directed links. Both graphs therefore have the same total number of links.
3. Mark target $t$ open when $N(t)$ contains no labeled image. Each open target gives one vote to every representative in $N(t)$. Count the votes received by image $j$, $H_j=\sum_{t\ {\rm open}}\mathbf1[j\in N(t)]$. With $m$ uniformly drawn labeled images, every target in the local arm would have the same probability $\binom{N-k}{m}/\binom Nm$ of staying open.
4. Freeze $H$ for 100 choices. Each time, maximize $\sum_j H_j\max(0,K(i,j)-c_j)$, then update the best similarities $c_j$. If all votes are zero use uniform weights. Acquire ordinary annotations and evaluate every labeled image with the common classifier and cosine 1NN.

**Example.** At $k=2$, let A list A,B; B list B,A; C list C,B; and D list D,C. After labeling A, only C and D are open. C votes for C and B. D votes for D and C. Gaussian coverage thus uses weights $(0,1,2,1)$ for A–D. B receives C’s vote even though C does not appear on B’s list.

### Discount support by label votes

Use the same radius-0.65 balls as the density arms. Let $B(j)$ be the ball around target $j$, including $j$. At the start of a batch, let $n_{tc}$ count labeled centers in $B(t)$ with observed label $c$, and $s_t=\sum_c n_{tc}$. Give each target $j$ the total remaining support inside its ball, $\omega_j=\sum_{t\in B(j)}R_t$. Only $R_t$ differs between these two arms:

| Arm | Remaining support at $t$ |
|---|---|
| Uncovered targets | $R_t=\mathbf1[s_t=0]$. Each target counts until its first labeled center covers it. |
| Discount by vote margin | $R_t=q^{m_t}$, where $m_t$ is the largest minus second-largest class vote count at $t$. An empty ball or a tie gives $m_t=0$ and $R_t=1$. |

Estimate $q$ from *already labeled* annotations in the current history. Across targets, $T=\sum_t\binom{s_t}{2}$ counts pairs of labeled images covering the same target, and $D=T-\sum_{t,c}\binom{n_{tc}}{2}$ counts disagreeing pairs. Set $q=(1+D)/(2+T)$. One pair covering several targets contributes once per target. For example, a label tally of two cats and one dog has $m_t=1$, so $R_t=q$. Three cats gives $R_t=q^3$. Both arms revert to unit weights if the complete weight vector is zero. Of the two radius-support rules, only the discounted arm uses annotation values to choose labeled images. The actual noise rate and the clean training labels are unavailable to it during a noisy run.

The two square-root support arms replace the final sum with $\omega_j=\sqrt{\sum_{t\in B(j)} R_t}$. The operation comes after the neighborhood sum. A neighborhood with total remaining support 16 gets weight 4. Compare each square-root version to the same residual rule above to isolate this change.

### Give uncertainty to uncovered neighbors

Let $O_t=\mathbf1[s_t=0]$ mean that target $t$ has no labeled radius neighbor. Let $b_t=1+u_t$ be the original bootstrap disagreement weight defined below. The hard count is $H_j=\sum_{t\in B(j)}O_t$.

| Target weight | Where uncertainty enters |
|---|---|
| $\sum_{t\in B(j)}O_t b_t$ | Each uncovered neighbor contributes its own $1+u_t$. |
| $H_j b_j$ | Count the uncovered neighbors, then multiply by the center target's $1+u_j$. |

**Center weighting, step by step**

1. Start with the same first 100 MaxHerding labeled images. Each pool image is a possible target whose representation can improve.
2. For target $j$, count its neighbors within radius 0.65 that still have no labeled neighbor. This yields $H_j$.
3. Among the $m$ labeled images, find the nearest to $j$ and read its observed label $y$. Set it aside. Draw $m$ times from the other $m-1$ labeled images, allowing repetition. The probability that the nearest drawn label differs from $y$ is $u_j$. Compute it exactly by ranking backups nearest first. Backup $k$ wins with probability $[(m-k)/(m-1)]^m-[(m-k-1)/(m-1)]^m$. Sum over backups whose labels differ from $y$.
4. Freeze $\omega_j=H_j(1+u_j)$ for the batch. Multiply each target's positive Gaussian coverage improvement by its weight and sum. Buy the available image with the largest sum, then update coverage.
5. After 100 such choices, obtain their usual training annotations, train on every labeled image, and recompute $H$ and $u$ for the next batch.

**Three labeled images, two candidates.** For target $j$, the nearest labeled image says cat. Its two backups, nearest first, say dog and cat. In three draws from the backups, dog wins whenever it appears: $u_j=1-(1/2)^3=7/8$. If $H_j=2$, then $\omega_j=2(1+7/8)=3.75$. Candidate A improves a different target by 0.30, with $H=1$ and $u=0$. Candidate B improves $j$ by 0.12. All other gains are zero.

| Selection rule | A's score | B's score | Buy |
|---|---:|---:|---|
| Plain MaxHerding | 0.30 | 0.12 | A |
| Hard support $H$ | 0.30 | $2\times0.12=0.24$ | A |
| Center $H(1+u)$ | 0.30 | $3.75\times0.12=0.45$ | B |

Earlier work multiplied a candidate’s informativeness by its average similarity to the pool. Here the neighbor count changes as labeled images cover the pool, and it weights each target inside the sum used to score a candidate. Comparing $H(1+u)$ against $H$ isolates how much the uncertainty factor adds. [Settles and Craven, §3.4](https://aclanthology.org/D08-1112.pdf)

### Place uncertainty on each uncovered neighbor

1. Begin with the same 100 MaxHerding labeled images. For a target image $j$, list its neighbors $B(j)$ within the original BYOL radius. Mark neighbor $t$ open when no labeled image is in its radius ball, $O_t=\mathbf1[B(t)\cap L=\varnothing]$.
2. For **each open neighbor $t$**, sort the $m$ labeled images by distance to $t$. Note the observed label of the nearest labeled image and set it aside. Draw $m$ times with replacement from the remaining $m-1$ labeled images. Let $u_t$ be the probability that the closest drawn labeled image gives a different label. The probability that backup rank $k$ wins is $[(m-k)/(m-1)]^m-[(m-k-1)/(m-1)]^m$. Sum these probabilities over backups whose labels differ from the original nearest label.
3. Give target $j$ weight $\omega_j=\sum_{t\in B(j)} O_t(1+u_t)$. Raw H gives each open neighbor one vote. Center placement first counts the open neighbors, then multiplies the whole count by $1+u_j$. **Inner placement gives each open neighbor its own $1+u_t$ before adding.**
4. Freeze those weights for the batch. Score each available candidate $i$ by $\sum_j\omega_j\max(0,K(j,i)-c_j)$ and choose the largest. Update Gaussian coverage after every choice. After 100 choices request the usual 100 annotations, train on all labeled images, and repeat. This uses only labels obtained in ordinary batches.

**Worked choice.** There are two labeled cats and one labeled dog. For target B, two of its neighbors are still open. List the three labels nearest first around each location:

| Location | Nearest labeled image | Backups, nearest first | Probability of a different backup label |
|---|---|---|---:|
| Target B | cat | cat, dog | $1/8$ |
| First open neighbor | dog | cat, cat | $1$ |
| Second open neighbor | cat | dog, cat | $7/8$ |

There are three draws from two backups. The nearer backup appears at least once with probability $1-(1/2)^3=7/8$. The farther one wins only when all three draws choose it, with probability $1/8$.

Candidate B improves Gaussian coverage of target B by 0.14. Candidate A improves a different target by 0.40. A’s target has one open neighbor, and both that neighbor and A’s target have $u=1/8$. All other Gaussian gains are zero.

| Rule | A’s score | B’s score | Buy |
|---|---:|---:|---|
| Raw H | $1\times0.40=0.40$ | $2\times0.14=0.28$ | A |
| Center $H_j(1+u_j)$ | $1.125\times0.40=0.45$ | $2(1+1/8)\times0.14=0.315$ | A |
| Inner $\sum_t O_t(1+u_t)$ | $1.125\times0.40=0.45$ | $[(1+1)+(1+7/8)]\times0.14=0.5425$ | **B** |

### Compare neighbors in two image representations

1. Begin with the original 100 MaxHerding labeled images. Compute the uncovered-neighbor count $H_j$ on BYOL features. For each target $j$, rank all $m$ labeled images by proximity twice, once in BYOL and once in Barlow Twins. Both lists contain the same images and observed labels.
2. In each list, sample $m$ labeled images with replacement. The probability that rank $k$ is the closest sampled labeled image is $s_k=((m-k+1)/m)^m-((m-k)/m)^m$. Sum these probabilities by class to obtain $p_c$ in BYOL and $q_c$ in Barlow Twins.
3. Compare the lists in two ways. Disagreement between encoders is $d=\tfrac12\sum_c(p_c-q_c)^2$. Ambiguity within encoders is $a=1-\tfrac12\sum_c(p_c^2+q_c^2)$. Together they equal the probability that independent labels sampled from the two lists disagree, $1-\sum_c p_c q_c=d+a$.
4. Change only the target weight. The primary arm uses $\omega_j=H_j(1+d)$. Its two-encoder control uses $\omega_j=H_j(1+a)$. For example, buy one cat and one dog. Suppose BYOL ranks the cat first and Barlow ranks the dog first. In two draws the nearest labeled image appears with probability $1-(1/2)^2=3/4$, giving $p=(0.75,0.25)$ and $q=(0.25,0.75)$. Then $d=0.25$ and $a=0.375$. If $H_j=4$, the two weights are $5$ and $5.5$. If both encoders rank the cat first, $d=0$ and the primary weight returns to $4$.
5. Select 100 images with the original BYOL Gaussian gain, reveal their usual training labels, and repeat. Both the original neural classifier and cosine 1NN use BYOL features and all labeled images. Barlow contributes only during acquisition.

Earlier co-testing work selected examples where different views disagree. This experiment separates two sources of disagreement and uses each inside the same target weight. [Muslea, Minton and Knoblock, AAAI 2000](https://cdn.aaai.org/AAAI/2000/AAAI00-095.pdf)

### Refresh support after every choice

1. Begin with the same original 100 MaxHerding labeled images. Let $S$ contain both previous labeled images and images already chosen for the current batch. For each image $j$, its radius ball $B(j)$ includes itself and all eligible images at BYOL distance strictly below 0.65.
2. The raw support comparator sets $H_j=\sum_{t\in B(j)}\mathbf1[B(t)\cap S=\varnothing]$ at the start of the batch. Both arms use $\omega_j=H_j$ inside the original Gaussian score. Select the available image with the largest total weighted improvement.
3. **Change only the time when $H$ is updated.** As soon as you select a location $i$, add it to $S$, update Gaussian coverage, and recalculate $H_j(S)$ using the newly occupied locations. Raw H updates its Gaussian coverage each time too, but waits until the next batch to recalculate $H$.
4. After 100 choices, request all 100 ordinary annotations together and train the same classifier on every labeled image. Acquisition uses only the selected locations, so it can update the counts before their labels arrive.

**Example.** Two candidates each improve Gaussian coverage of one target by 0.1. Their targets originally counted three and two uncovered neighbors. An earlier choice in this batch covers two neighbors of the first target. Raw H still scores the candidates 0.3 and 0.2, so it picks the first. Updating H gives 0.1 and 0.2, so it picks the second.

Every remaining open count and positive Gaussian improvement can only fall as more images are selected. This makes the previous candidate score an upper bound for the next choice and permits exact lazy selection.

### One vote per uncovered image

1. Start with the original 100 MaxHerding labeled images. Draw a link between eligible unit BYOL features within radius 0.65. Also link each image to itself. Let $A_{jt}=1$ when the link exists and $d_t=\sum_j A_{jt}$ be the number of recipients of image $t$’s vote.
2. At each batch, put $O_t=1$ when no labeled image is linked to $t$, otherwise zero. The original hard support assigns $H_j=\sum_t A_{jt}O_t$ to target $j$. **Change only the vote size**, giving target $j$ weight $\omega_j=\sum_t A_{jt} O_t/d_t$.
3. Every uncovered image now spends exactly one vote, since $\sum_j A_{jt}/d_t=1$. For three mutually linked uncovered images and a fourth isolated uncovered image, raw H gives $[3,3,3,1]$; the shared votes give $[1,1,1,1]$. On a regular graph the weights differ by a common factor, so both rules rank candidates identically.
4. Freeze the weights for the next 100 greedy Gaussian choices. After each choice, update the closest selected similarity for each target. If every target is covered, use uniform weights. Obtain the standard annotations and use them all in the original classifier. Recompute coverage for the next batch.

### Average support over all Gaussian cutoffs

1. Begin with the same original 100 MaxHerding labeled images. For pool image $t$, let $c_t$ be its greatest Gaussian similarity to any labeled image. Let $K_{jt}$ be the Gaussian similarity between images $j$ and $t$.
2. At a chosen similarity cutoff $\theta$, $j$ can newly represent $t$ when $c_t<\theta\leq K_{jt}$. Summing these indicators gives the count $H_j(\theta)$. Fixed-radius H uses one cutoff.
3. **Average that count across every cutoff from 0 to 1.** Each pair contributes the length of its interval. This gives $\omega_j=\int_0^1 H_j(\theta)\,d\theta=\sum_t\max(0,K_{jt}-c_t)$. The sum includes all pool targets, including $j$. It is evaluated exactly. If every weight is zero, use unit weights.
4. Freeze $\omega$ for the next 100 choices. For candidate $i$, calculate $\sum_j\omega_j\max(0,K_{ij}-c_j)$. Choose the largest and update $c_j$ after every choice. Request all 100 ordinary annotations together and use every labeled image in the same classifier.

**Example.** Two targets have current similarities $0.3,0.6$. Image $j$ reaches them with similarities $0.7,0.8$. At cutoff $0.65$ both can be newly represented. At $0.75$ only the second can. Their contribution averaged over all cutoffs is $(0.7-0.3)+(0.8-0.6)=0.6$. If these are the only improvements, $j$ receives weight $0.6$ in the next batch’s Gaussian score.

### Cluster label uncertainty

Use the same frozen 100-way feature partition. For a target in cluster $g$, let $n$ be its number of labels and $n_c$ the observed count of class $c$. The posterior class proportions under a symmetric Dirichlet prior with total concentration one have mean $p_c=(n_c+1/100)/(n+1)$. Set

$$
\omega_j=\frac{1-\sum_{c=1}^{100}p_c^2}{n+2}.
$$

This is the sum of the posterior variances of the 100 class proportions. For two labeled images, [cat, cat] gives weight 0.1375, while [cat, dog] gives 0.1931. Both have the same denominator. Their observed disagreement changes the numerator. The counts-only control uses $\omega_j=1/(n+2)$. In the 5,000-image pilots, a further pair divided both weights by $n+2$ once more. For the label-aware arm this gives the expected reduction in summed variance from one more label drawn from that cluster. These quantities model uncertainty in the *observed* class proportions. The classifier still trains on each individual observed label.

### Published and matched references

| Reference | Weight |
|---|---|
| MaxHerding | $1$. Every target has the same importance. |
| Lab U-Herding (fixed bandwidth) | $1-(p_{(1)}-p_{(2)})$, using the two largest calibrated class probabilities from labeled training annotations. |
| Original additive weight | $1+u_j$. For the $m$ labeled images sorted nearest to target $j$, put aside the closest. Draw $m$ times with replacement from the other $m-1$. $u_j$ is the probability that the nearest drawn image and the original closest image have different observed labels. |
| Base neighbor JS | $1+$ the graph-weighted mean Jensen–Shannon divergence between a target's one-step class belief and its neighbors’ beliefs, divided by $\ln 2$. |

The direct reference is published MaxHerding. The fixed-bandwidth lab U-Herding comparison uses the same Gaussian selector to isolate the weight. [MaxHerding paper](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/11051.pdf)

The scorecard also compares full published selectors, each with its own first 100 labeled images. ProbCover uses its radius-cover rule. TypiClust chooses typical images from underrepresented clusters. Released U-Herding uses the authors’ native margins, adaptive Gaussian bandwidth and candidate cap. The NPC and Weighted NPC tables replay Netta’s labeled images and train the same classifier on every labeled annotation. The app’s Published controls page shows the separate paper pipeline with label filtering. [ProbCover paper](https://openreview.net/pdf?id=u6MpfQPx9ck) · [TypiClust paper](https://proceedings.mlr.press/v162/hacohen22a.html) · [U-Herding paper](https://arxiv.org/abs/2412.20644) · [Netta’s NPC paper](https://arxiv.org/abs/2504.04506)

### Run each arm

~~~text
Use identical eligible images, frozen features, annotation draws and seed.
Start with no labeled images; apply unit weight for the shared first batch.
For each batch of 100:
    Compute the arm's target weights using only information then available.
    Hold them fixed throughout the batch, except for the per-choice refresh arm.
    Initialize coverage using all labeled centers.
    Repeat 100 times:
        Select the available candidate with the largest weighted coverage gain.
        Update each target's coverage with that candidate.
        In the per-choice refresh arm, also recompute the uncovered-neighbor weights.
    Append the 100 selected images and their observed annotations.
    Evaluate with the same 300-epoch neural classifier and cosine 1NN on all labeled images.
Repeat through 2,000 labels.
~~~

The experiment uses the 45,000 / 5,000 / 10,000 train-pool, validation and clean-test split. CIFAR-100N uses the fixed human fine-label vector after checking the clean training indices against the feature bank. Symmetric and asymmetric noise use their own shared draws at each of 20%, 30%, 40% and 50%. The scorecard compares each fixed acquisition rule across all conditions. [MaxHerding](https://arxiv.org/abs/2407.12212) · [U-Herding](https://proceedings.iclr.cc/paper_files/paper/2025/hash/0302fb83c62991efbccf0a003e4f5a92-Abstract-Conference.html) · [ProbCover](https://arxiv.org/abs/2205.11320) · [TypiClust](https://proceedings.mlr.press/v162/hacohen22a.html)
