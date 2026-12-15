### Two ways to use the same neighbor count

**1. Start with the baseline.** Normalize every image feature to length one. Use plain ProbCover or MaxHerding to choose the first 100 images. Get their labels. Call the labeled set $L$.

**2. Count uncovered neighbors once per batch.** Draw a ball of radius $r$ around each image $j$. Count images $t$ inside it that are outside every labeled image’s ball. Include $j$ itself if it is uncovered.

$$
H_j=\sum_{t:\,d(j,t)<r}\mathbf 1\{\min_{\ell\in L}d(\ell,t)\ge r\}
$$

Here $d$ is Euclidean distance between normalized features. If 3 of 8 images in the ball are already covered, $H_j=5$. This gives more weight to areas with many uncovered images.

**3. Choose the next 100 images one at a time.** Both variants replace the baseline weight $1$ with $H_j$. Only the way a candidate $i$ helps target $j$ differs.

| Method | Similarity $K_{ij}$ | What counts as improvement? |
|---|---|---|
| ProbCover + ProbCover | $\mathbf 1\{d(i,j)<r\}$ | Newly cover the target |
| MaxHerding + ProbCover | $e^{-d(i,j)^2}$ | Move closer to the target |

Let $C_j$ be the largest similarity to any labeled image or image already selected in this batch. Pick the available image with the highest score.

$$
\mathrm{score}(i)=\sum_j H_j\max(0,K_{ij}-C_j)
$$

For a target with $H_j=5$, newly covering it adds **5** to the ProbCover score. Raising its similarity from 0.6 to 0.8 adds **1** to the MaxHerding score.

**4. Update and repeat.** Update $C_j$ after every pick. Keep $H_j$ fixed through the batch. Get the 100 labels, add them to $L$, evaluate with the same MLP and 1NN, then repeat from step 2.
