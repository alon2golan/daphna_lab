## One shared MaxHerding selector

Each candidate changes one number per *target image* $j$, its weight $\omega_j$. Suppose $i$ is an image we could buy. Normalize each frozen BYOL embedding $z$ to unit length and define $K(j,i)=\exp(-\lVert z_j-z_i\rVert^2)$. Let $c_j$ be the largest similarity of target $j$ to a purchased image or an image already chosen for this batch. Initialize $c_j=0$ when there are no purchases.

$$
i^*=\arg\max_{i\text{ available}} \sum_j \omega_j\max\{0,K(j,i)-c_j\}.
$$

### Radius density

Before any labels are purchased, count the other eligible images within Euclidean distance 0.65 of target $j$ on the unit embeddings. Include $j$ once to obtain $d_j$. The two arms use $\omega_j=d_j$ and $\omega_j=\sqrt{d_j}$. A target with eight neighbors gets weight 9 or 3, respectively. The radius comes from the released ProbCover geometry. Both arms still purchase images using the Gaussian MaxHerding score above. After the shared first 100 purchases these weights stay fixed.

### Cluster balance

Before any labels are purchased, divide the 45,000 eligible unit embeddings into $G=100$ clusters by spherical k-means. Let $n_g$ count all images in cluster $g$. At each later batch, let $m$ be the number of images already bought and $l_g$ the number of those purchases in $g$. With one starting count per cluster, its purchased share is $q_g=(l_g+1)/(m+G)$. For each target $j$ in $g$, set

$$
\omega_j=\pi_g/q_g.
$$

One arm sets the desired share to the cluster's fraction of the pool, $\pi_g=n_g/45{,}000$. The other sets $\pi_g=1/G$. A cluster with a purchased share of 1% and a population share of 2% receives weight 2 under the population rule and 1 under the equal-share rule. None of the six adaptive weights reads annotation values. For each rule, the purchase sequence can therefore serve all ten annotation conditions. The evaluators receive the appropriate observed labels for that condition.

### Reduce average predictive variance

Consider a linear ridge model with unit regularization. For the first arm, use each image's unit BYOL embedding $\phi_i=z_i$. For the second, $\phi_i$ is the mean of its 13 nearest *other* eligible unit embeddings. Keep the mean at its original length. Both arms retain the original $K(j,i)$ in the selector.

Using the already purchased indices $L$ and all $N$ eligible images, form

$$
A=I+\sum_{i\in L}\phi_i\phi_i^\top,\qquad M=\tfrac1N\sum_i\phi_i\phi_i^\top.
$$

The average prediction variance with this linear model is proportional to $\operatorname{tr}(M A^{-1})$. A label at target $j$ would add one observation, changing $A$ to $A+\phi_j\phi_j^\top$. Give that target the resulting reduction in average variance as its coverage weight:

$$
\omega_j=\frac{\phi_j^\top A^{-1} M A^{-1}\phi_j}{1+\phi_j^\top A^{-1}\phi_j}.
$$

Recompute these weights before each batch. The hypothesized benefit is choosing centers that cover many targets whose features would fill gaps in the purchased set. This is classical V-optimal design used as a *target weight* inside MaxHerding. The measured neural classifier and 1NN still train on the original features and all purchased annotations. [Transductive experimental design](https://www.dbs.ifi.lmu.de/~tresp/papers/icml2006_actv.pdf)

### Published and matched references

| Reference | Weight |
|---|---|
| MaxHerding | $1$. Every target has the same importance. |
| Lab U-Herding (fixed bandwidth) | $1-(p_{(1)}-p_{(2)})$, using the two largest calibrated class probabilities from purchased training annotations. |
| Original additive weight | $1+u_j$. For the $m$ purchased images sorted nearest to target $j$, put aside the closest. Draw $m$ times with replacement from the other $m-1$. $u_j$ is the probability that the nearest drawn image and the original closest image have different observed labels. |
| Base neighbor JS | $1+$ the graph-weighted mean Jensen–Shannon divergence between a target's one-step class belief and its neighbors’ beliefs, divided by $\ln 2$. |

### Run each arm

~~~text
Use identical eligible images, frozen features, annotation draws and seed.
Start with no purchases; apply unit weight for the shared first batch.
For each batch of 100:
    Compute the arm's target weights using only information then available.
    Freeze them for this batch.
    Initialize coverage using all purchased centers.
    Repeat 100 times:
        Buy the available candidate with the largest weighted coverage gain.
        Update each target's coverage with that candidate.
    Append the 100 selected images and their observed annotations.
    Evaluate with the same 300-epoch neural classifier and cosine 1NN on all purchases.
Repeat through 2,000 labels.
~~~

The experiment uses the 45,000 / 5,000 / 10,000 train-pool, validation and clean-test split. CIFAR-100N uses the fixed human fine-label vector after checking the clean training indices against the feature bank. Symmetric and asymmetric noise use their own shared draws at each of 20%, 30%, 40% and 50%. The scorecard compares each fixed acquisition rule across all conditions. [MaxHerding](https://arxiv.org/abs/2407.12212) · [U-Herding](https://proceedings.iclr.cc/paper_files/paper/2025/hash/0302fb83c62991efbccf0a003e4f5a92-Abstract-Conference.html) · [ProbCover](https://arxiv.org/abs/2205.11320) · [TypiClust](https://proceedings.mlr.press/v162/hacohen22a.html)
