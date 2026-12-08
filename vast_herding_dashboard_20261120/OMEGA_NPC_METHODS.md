## NPC acquisition weight experiment protocol

Start from Netta Shafir et al.’s released NPC on the 45,000-image BYOL pool. Acquisitions start empty. Each selected image returns one stored annotation. The original AUM filter, fixed radius 0.65, batches of 100, tie rule and 500-epoch Framework 2 classifier are shared across the NPC variations.

### 1. Acquire the shared first batch

Construct the original radius graph on unit-normalized BYOL features. For each candidate, count the currently uncovered targets in its radius ball. Select the candidate with the highest count, update coverage and repeat for 100 images. Read their stored annotations. With unit weights the released selector reproduces the same ordered first batch.

### 2. Compute instability from AUM-kept annotations

Run the released internal AUM refresh and outer LowBudgetAUM pass. The detector trains a 101-class linear model for 40 epochs and assigns an extra, artificial class to $\lceil |L|/100\rceil$ threshold images from the unqueried pool. For a labeled image $i$, its AUM score is the mean difference between its observed-class logit and the highest rival logit over training visits $t$:

$$
a_i=\operatorname{mean}_t\bigl(f_t(i)_{\tilde y_i}-\max_{c\ne\tilde y_i} f_t(i)_c\bigr).
$$

Keep images whose scores reach the 80th percentile of the threshold images' scores. Each arm uses its own actual acquisition history and keep mask. At the beginning of the next batch only the balls of these kept centers count as previously covered. For each target $j$, rank the $m$ kept anchors by their BYOL similarity, nearest first, and call their observed classes $y_1,\ldots,y_m$. Hide the first and draw $m$ times with replacement from the remaining anchors. The probability that the nearest drawn class differs from $y_1$ is

$$
u_j=\sum_{k=1}^{m-1}\left[\left(\frac{m-k}{m-1}\right)^m-
\left(\frac{m-k-1}{m-1}\right)^m\right]\mathbf1[y_{k+1}\ne y_1].
$$

Use unit weights with fewer than two kept anchors. If a target's nearest kept label is bus and the resampled prediction differs with probability 0.8, this target contributes 1 in ordinary NPC, 0.8 in risk-only NPC and 1.8 in additive NPC.

### 3. Change one term in the released query score

Let $U_i$ be candidate $i$’s currently uncovered targets under the original NPC coverage mask. Freeze the target weights throughout each batch.

| Method | Candidate score |
|---|---:|
| Ordinary NPC | $\sum_{j\in U_i}1$ |
| NPC with additive risk | $\sum_{j\in U_i}(1+u_j)$ |
| NPC with risk weight | $\sum_{j\in U_i}u_j$ |

Released Weighted NPC supplies an additional published comparison. It assigns weights according to coverage by suspected noisy centers and the estimated clean fraction.

~~~text
For each batch after the shared first 100:
    Take the retained set produced by the released AUM pass on the current labeled images.
    Compute target weights using only retained observed labels.
    Build the native NPC coverage mask.
    For each of 100 selections:
        Score each eligible candidate by summing weights of newly covered targets.
        If every remaining eligible score is zero, use the original target counts.
        Select with the original tie rule, then update coverage using the release code.
    Read the 100 stored annotations and continue with the released AUM pipeline.
    Evaluate the released classifier; also score cosine 1NN on all and on retained labels.
~~~

Reported differences pair each arm with the reference at the same annotation condition and budget. Acquisition and training use the official human labels for CIFAR-100N, and each synthetic condition uses its shared fixed noise vector. The test targets are the original clean CIFAR-100 labels.
