## All-label herding with four choices of target weight

MaxHerding, lab U-Herding, base neighbor JS and the additive uncertainty rule use the same 45,000-image BYOL pool, first 100 picks, 100-image query batches, evaluator and annotation vectors. Each image supplies one observed label. CIFAR-100N uses the official fixed human fine-label vector aligned to the feature bank. Test targets are the original clean CIFAR-100 labels.

### 1. Measure marginal coverage

Normalize $z_i=x_i/\lVert x_i\rVert_2$ and compute $S_{ji}=\exp(-\lVert z_j-z_i\rVert_2^2)$. Let $L$ be the acquired images and $B$ the choices made so far in the current batch. A target's current coverage is $c_j=\max_{a\in L\cup B} S_{ja}$, with initial coverage zero when the set is empty. All four arms use the same native greedy choice:

$$
i^*=\arg\max_{i\notin L\cup B}\sum_j\omega_j\max(0,S_{ji}-c_j).
$$

### 2. Choose one weighting rule

| Arm | Target weight $\omega_j$ |
|---|---|
| MaxHerding | $1$ |
| U-Herding, lab fixed bandwidth | $1-(p_{j,(1)}-p_{j,(2)})$, using the two largest calibrated classifier probabilities |
| Base neighbor JS | $1+\sum_k K_{jk}\mathrm{JS}(q_j,q_k)/(\ln 2\sum_k K_{jk})$ |
| Additive herding | $1+u_j$, using nearest-label instability from all purchased annotations |

For U-Herding, the lab calibrates the acquisition classifier on a held-out portion of the purchased labels. For base JS, $q_j$ is the target's one-step class belief on the graph formed by the union of 13-nearest-neighbor edges. The edge weight is $K_{jk}=\exp[-\lVert z_j-z_k\rVert^2/\max(r_jr_k,10^{-10})]$, with $r_j$ the 13th-neighbor distance floored at $10^{-6}$. JS is the mean of the two distributions’ KL divergences to their midpoint. The additive rule replaces the entire weight in each reference; its score contains one uniform term.

For additive herding, order the $m$ purchased images by similarity to target $j$; break ties in acquisition order. Write their observed classes as $y_1,\ldots,y_m$. Hide the closest image and draw $m$ times with replacement from the backups. Compute the probability that the closest drawn image disagrees with $y_1$ exactly:

$$
u_j=\sum_{k=1}^{m-1}\left[\left(\frac{m-k}{m-1}\right)^m-\left(\frac{m-k-1}{m-1}\right)^m\right]\mathbf 1[y_{k+1}\ne y_1].
$$

For three neighbors labeled A, B, A, this is $7/8$. The target's additive weight is therefore $1.875$; MaxHerding assigns it $1$.

### 3. Buy 100 annotations and repeat

~~~text
Start with L empty. Use unit weights for the first 100 purchases in every arm.
At the start of each later batch:
    Compute target weights from the selected arm and the observed history L.
    Freeze these weights for the batch and initialize coverage using L.
    Repeat 100 times:
        Select the available candidate maximizing weighted marginal coverage.
        Break exact ties by the original pool-index order.
        Update every target's coverage with this candidate.
    Buy the 100 stored annotations and append all of them to L.
    Evaluate all acquired observations using the lab’s 300-epoch MLP and cosine 1NN.
Repeat until 2,000 labels.
~~~

Every gain compares the same annotation condition, budget and evaluator. Each arm follows its own queries after the shared first 100 purchases.
