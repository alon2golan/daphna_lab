## Select the next batch with MaxHerding

All arms use the same frozen BYOL features, eligible pool and batches of 100. Every purchased label enters the 300-epoch neural classifier and cosine 1NN evaluation. Synthetic annotations are fixed across methods. The separate CIFAR-100N condition uses the original human labels, aligned to the feature bank. Accuracy uses the 10,000 clean test labels.

### 1. Score the coverage gained by a candidate

Let $L$ be the purchased images and $B$ the choices made so far in this batch. On unit features, $K(j,i)=\exp(-\lVert z_j-z_i\rVert^2)$. Target $j$ has current coverage $c_j=\max_{a\in L\cup B}K(j,a)$ (zero initially). Every arm buys the available image with the largest score

$$
\sum_j \omega_j\max\{0,K(j,i)-c_j\}.
$$

### 2. Compute the target weight

Order the $m$ purchased images by similarity to target $j$, nearest first. Call their observed labels $y_1,\ldots,y_m$. Resolve equal similarities in purchase order. Temporarily put aside the first neighbor, whose label $y_1$ is the current prediction.

| Reference | Target weight |
|---|---|
| MaxHerding | $1$ |
| Original additive weight | $1+u_j$. Draw $m$ times with replacement from all $m-1$ backups. $u_j$ is the probability the nearest drawn backup disagrees with $y_1$. |
| U-Herding (lab fixed bandwidth) | $1-(p_{(1)}-p_{(2)})$, where $p_{(1)}$ and $p_{(2)}$ are the two highest calibrated class probabilities. |
| Base neighbor JS | $1+$ graph-weighted mean JS divergence between the target and its neighbors’ one-step class beliefs, divided by $\ln 2$. |

**Two ablations** split the backups by rank. Group $A$ contains ranks $2,4,6,\ldots$ and $B'$ contains $3,5,7,\ldots$. In each group $g$ of size $n$, independently draw $n$ times with replacement. Let $q_g(c)$ be the probability that the nearest drawn backup has class $c$. Compute this exactly. Group rank $r$ (nearest is $r=1$) has probability

$$
p_r=\left(\frac{n-r+1}{n}\right)^n-\left(\frac{n-r}{n}\right)^n,\qquad
q_g(c)=\sum_{r:\,y_{g,r}=c}p_r.
$$

| Weight under test | $\omega_j$ |
|---|---|
| Both backups disagree with the nearest label | $1+(1-q_A(y_1))(1-q_{B'}(y_1))$ |
| Backups agree on the alternative | $1+\sum_{c\ne y_1} q_A(c)q_{B'}(c)$ |

The second row counts only draws in which the two groups support **the same alternative class**. For example, suppose $y_1$ is cat, group $A$ is [dog, cat], and group $B'$ is [bird, cat]. In two draws a group's closer backup appears with probability $3/4$. The first weight is $1+(3/4)^2=1.5625$. The second is $1$ because the two groups support different alternatives. The hypothesis is that agreement on a specific alternative identifies more useful regions to label.

**Third ablation.** Let $v_j=1-(p_{(1)}-p_{(2)})$ be the lab U-Herding weight. Multiply it by the original additive instability, $\omega_j=v_j(1+u_j)$. This gives four matched combinations:

|  | Uniform starting weight | Calibrated margin starting weight |
|---|---|---|
| Without backup instability | MaxHerding, $1$ | U-Herding, $v_j$ |
| With backup instability | Original additive, $1+u_j$ | U-Herding × additive instability, $v_j(1+u_j)$ |

Against U-Herding, the comparison measures the effect of adding backup instability. Against the original additive rule, it measures the effect of introducing the classifier margin.

**Bonus size ablation on the two 5,000-image pools.** Call the consensus bonus $s_j$. On each arm's current purchase history, compute the mean of each bonus over the pool. The two extra weights are $1+u_j\bar s/\bar u$ (original priorities, consensus mean bonus) and $1+s_j\bar u/\bar s$ (consensus priorities, original mean bonus). A zero denominator gives unit weights. The paired cosine 1NN results are in the small-pool section of the scorecard.

### 3. Query and evaluate

~~~text
Start with L empty. Use unit weights for the first 100 purchases.
For each later batch:
    For each target j, order purchased images by similarity.
    Compute its weight using the chosen arm. Freeze weights until the next batch.
For each batch, including the first:
    Initialize coverage from L.
    Repeat 100 times:
        Select the candidate with the greatest weighted coverage gain.
        Update coverage and remove that candidate from the available choices.
    Buy the 100 observed labels and append them all to L.
    Evaluate the same two classifiers on their full purchased histories.
Stop at 2,000 labels.
~~~

The proposed change is the target weight in the published weighted-coverage objective. The four references and all three new arms share the selector and classifier protocol. [MaxHerding, ECCV 2024](https://arxiv.org/abs/2407.12212) · [U-Herding, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/0302fb83c62991efbccf0a003e4f5a92-Abstract-Conference.html)
