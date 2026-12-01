## Risk-only herding experiment protocol

The acquisition pool contains 45,000 CIFAR-100 images represented by frozen BYOL features. Each query returns a single stored annotation. CIFAR-100N uses the official human fine labels in training-image order. All evaluations use the 10,000 original clean test images.

### 1. Set up MaxHerding

Normalize each feature $x_i$ to $z_i=x_i/\lVert x_i\rVert_2$. The similarity between a target $j$ and a candidate $i$ is

$$
S_{ji}=\exp(-\lVert z_j-z_i\rVert_2^2).
$$

Start with an empty ordered list of purchased examples $L$. Every method uses unit weights for its first 100 purchases.

### 2. Compute the target's weight

At the start of each subsequent batch, sort the $m$ purchased images by similarity to target $j$, nearest first, breaking equal similarities by acquisition order. Write their observed labels as $y_1,\dots,y_m$. The 1NN prediction is $y_1$.

Temporarily hide the nearest image. Draw $m$ times with replacement from the remaining $m-1$ images. Let $u_j$ be the probability that the closest drawn image predicts a different class. The implementation calculates this probability directly. For backup rank $k=1,\dots,m-1$,

$$
b_k=\left(\frac{m-k}{m-1}\right)^m-\left(\frac{m-k-1}{m-1}\right)^m,
\qquad u_j=\sum_{k=1}^{m-1}b_k\,\mathbf{1}[y_{k+1}\ne y_1].
$$

| Rule | Target weight |
|---|---:|
| MaxHerding | $1$ |
| Additive uncertainty control | $1+u_j$ |
| Risk-only herding | $u_j$ |

If every risk is zero, use unit weights for that batch. For neighbors labeled **A, B, A**, the backup B appears in three draws with probability $1-(1/2)^3=7/8$. Risk-only therefore gives the target weight 0.875. Three agreeing labels get weight zero.

### 3. Buy the next 100 annotations

~~~text
Repeat until 2,000 labels:
    Compute the target weights from L. Freeze them for this batch.
    B ← empty list
    coverage[j] ← max similarity to any purchased image, or 0 if L is empty
    Repeat 100 times:
        gain[i] ← sum over targets j of weight[j] × max(0, S[j,i] − coverage[j])
        i ← available candidate with greatest gain; break ties by lowest pool index
        Append i to B
        coverage[j] ← max(coverage[j], S[j,i])
    Read the stored annotation of each image in B and append the observations to L.
    Evaluate the original 300-epoch classifier and cosine 1NN on the clean test set.
~~~

The weighted objective equals expected similarity coverage of targets whose prediction changes under the resampling experiment. With ordinary bootstrap draws from all $m$ images, a change requires omitting the first image; its probability is $(1-1/m)^m u_j$. The multiplier is common to every target, so risk-only selects the same images either way. The additive control uses the conditional scale above.
