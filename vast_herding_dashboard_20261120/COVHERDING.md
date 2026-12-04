### One selection rule

1. Represent each of the 45,000 training images by a unit-length BYOL vector. Start with no purchases. Buy the first 100 using unit weights and the pool rule below. Each family shares its own first 100 across its variants.
2. Let $L$ be the purchased images and $S$ the eligible images considered this round. **Full pool** uses every remaining image and fixes $h=1$. **Released** uses a seeded sample of up to 35,000 remaining images for candidates and targets. It starts at $h=1$, then sets $h$ to the smallest positive distance between two purchases. Previously purchased images provide coverage in both families.
3. Compute a weight $\omega_j$ for each target $j$ in $S$ using the table below. Freeze these weights for the next 100 choices. A purchased target contributes zero gain.
4. For each pair of images, compute $K_{ij}=\exp(-\lVert z_i-z_j\rVert^2/h^2)$. Initialize $c_j$ to the highest similarity between target $j$ and a purchased image, or zero before the first purchase.
5. Pick the available image $i$ with the largest $\sum_{j\in S}\omega_j\max(0,K_{ij}-c_j)$. Set $c_j\leftarrow\max(c_j,K_{ij})$, remove $i$ from the available choices, and repeat until 100 images are chosen. Exact ties follow pool order in the full selector and sampled order in the released selector.
6. Buy one annotation per chosen image, add the batch to $L$, and return to step 2. At each evaluation budget, train the same neural classifier on all purchased annotations. Cosine 1NN predicts from the nearest purchased image. Both use clean test labels.

### Computing the weights

- **Coverage.** On this round’s map $L\cup S$, $N_j$ contains images within BYOL distance $<0.65$ of $j$, including $j$. Let $O_t=1$ if image $t$ has no purchase within that distance, otherwise 0. Then $H_j=\sum_{t\in N_j} O_t$ counts uncovered neighbors. The radius 0.65 belongs to the count; $h$ belongs to the Gaussian score. If all coverage weights vanish, use unit weights.
- **Classifier uncertainty.** Fit and calibrate the released acquisition classifier on purchased observations. Let $p_1,p_2$ be its two largest class probabilities for $j$. Its margin weight is $1-(p_1-p_2)$. The released unit and coverage arms override this weight after calibration.
- **Neighbor-label uncertainty.** Sort the $m$ purchases nearest-first for image $t$. Record the closest label, set that purchase aside, and draw $m$ times with replacement from the other $m-1$ purchases. $u_t$ is the probability that the nearest drawn purchase has a different label. The implementation sums the draw probabilities exactly. Write $b_t=1+u_t$.

### Differences only

| Method | Selector | Target weight | Change from its control |
|---|---|---|---|
| MaxHerding | Full pool | $1$ | Full-pool baseline |
| Uncovered-neighbor MaxHerding | Full pool | $H_j$ | Replace unit weight with the count of uncovered neighbors |
| Additive MaxHerding (1+u) | Full pool | $b_j$ | Add the target’s neighbor-label uncertainty to unit weight |
| Uncertainty-weighted neighbors | Full pool | $\sum_{t\in N_j} O_t b_t$ | Each uncovered neighbor contributes its own weight instead of 1 |
| Uncertainty-weighted center | Full pool | $H_j b_j$ | Every uncovered neighbor contributes the target’s weight instead of its own |
| Released U-Herding | Released | $1-(p_1-p_2)$ | Published adaptive selector and margin baseline |
| Released U-Herding · matched unit | Released | $1$ | Replace the margin with 1 inside the released selector |
| Uncovered-neighbor U-Herding | Released | $H_j$ | Replace the margin with the uncovered-neighbor count on the sampled map |
| Released additive (1+u) | Released | $b_j$ | Replace the margin with the target’s bootstrap weight |
| Released uncertainty-weighted neighbors | Released | $\sum_{t\in N_j}O_t b_t$ | Each uncovered neighbor in the sampled map supplies its own bootstrap weight |
| Released uncertainty-weighted center | Released | $H_j b_j$ | Multiply the sampled uncovered-neighbor count by the center’s bootstrap weight |

For example, two uncovered neighbors with $b_t=1.1$ and $1.8$ give $H_j=2$. Neighbor weighting gives $1.1+1.8=2.9$. If the center has $b_j=1.3$, center weighting gives $2\times1.3=2.6$.
