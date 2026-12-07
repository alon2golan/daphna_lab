### How a batch of 100 is chosen

1. Map each of the 45,000 eligible images to its unit-length BYOL vector $z_j$. Consider every unpurchased image as a possible next purchase. All six methods start with the same 100 images, selected by steps 3–4 with unit weights.
2. For subsequent batches, let $L$ be all images whose labels have been bought. Give each target image $j$ the weight in the table below. Freeze those weights for this batch.
3. Measure similarity by $K_{ij}=\exp(-\lVert z_i-z_j\rVert^2)$, with bandwidth 1. Set $c_j$ to the largest similarity between $j$ and any purchase, or zero if there are none.
4. Score each available candidate $i$ by $G(i)=\sum_j\omega_j\max(0,K_{ij}-c_j)$. Pick the largest score, breaking ties by pool order. For every target update $c_j\leftarrow\max(c_j,K_{ij})$. Repeat until 100 distinct candidates are chosen.
5. Obtain one annotation per selected image and add them to $L$. Repeat at the next budget. Evaluate with an MLP trained on all purchases and with cosine 1NN, which copies the closest purchased label. Both use clean test labels.

### Quantities used in the table

- $N_j$ contains all pool images within distance **strictly less than 0.65** of $j$, including itself. $O_t=1$ if $t$ has no purchased image within that radius, otherwise zero. $H_j=\sum_{t\in N_j}O_t$ counts uncovered neighbors. If all coverage weights vanish, use unit weights.
- $p_1,p_2$ are the largest two class probabilities from the acquisition classifier, calibrated using a held-out portion of purchased labels.
- $u_t$ measures how much the nearest-label prediction depends on one purchase. Sort the $m$ purchases by similarity to $t$. Set the closest aside and draw $m$ times with replacement from the other $m-1$. Then $u_t$ is the probability that the nearest drawn purchase carries a different label from the original closest one. The code sums the draw probabilities exactly. Write $b_t=1+u_t$.

### What changes between methods

Each example computes one target's weight. If candidate $i$ improves that target’s similarity by 0.2, its contribution to the candidate score is 0.2 times the weight shown.

| Method | Target weight | Example | Motivation |
|---|---|---|---|
| MaxHerding | $1$ | A similarity gain of 0.2 contributes 0.2. | Give every image equal importance when improving its representation. |
| U-Herding (full pool) | $1-(p_1-p_2)$ | Probabilities 0.50 and 0.35 give weight 0.85. | Favor targets where the classifier has difficulty choosing between classes. |
| Additive MaxHerding (1+u) | $b_j$ | If replacing the nearest purchase changes the predicted class with probability 0.3, the weight is 1.3. | Give extra weight to fragile predictions while retaining basic coverage everywhere. |
| Uncovered-neighbor MaxHerding | $H_j$ | Of five neighbors, two still lack a purchase nearby. Weight = 2. | Favor targets that could represent several still-uncovered images. |
| Uncertainty-weighted neighbors | $\sum_{t\in N_j}O_t b_t$ | Two uncovered neighbors with weights 1.1 and 1.8 give 2.9. | Give extra influence to the individual uncovered neighbors with fragile predictions. |
| Uncertainty-weighted center | $H_j b_j$ | With two uncovered neighbors and center weight 1.3, the weight is 2.6. | Prioritize a target when it represents uncovered images and its own prediction is fragile. |

### Why CovHerding and ProbCover can pick different images

ProbCover picks the candidate whose radius ball contains the most currently uncovered images. After each pick it marks that ball covered. CovHerding uses the same kind of count as a **target weight** at the start of the batch. Each pick then maximizes weighted **Gaussian similarity improvement** across the pool.

For example, consider a target 0.70 away from a candidate. ProbCover gives the candidate zero credit for that target because 0.70 exceeds 0.65. In CovHerding their similarity is $e^{-0.70^2}\approx0.613$. If the target’s current best similarity is 0.50 and its uncovered-neighbor count is 3, it contributes $3(0.613-0.50)\approx0.34$ to the candidate’s score.
