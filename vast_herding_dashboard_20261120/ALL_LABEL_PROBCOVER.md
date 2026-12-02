## Plain ProbCover and additive ProbCover

Both arms use the same 45,000 frozen BYOL training vectors, stored annotation vector, radius, first 100 purchases and seed. Each arm keeps every label it buys. CIFAR-100N uses the official fixed human fine labels in training-image order. All reported accuracies use the original 10,000 clean test images.

### 1. Cover nearby images

Normalize the features $z_j=x_j/\lVert x_j\rVert_2$. Candidate $i$ covers the ball $C_i=\{j:\lVert z_i-z_j\rVert_2<0.65\}$. Let $L$ be the images already bought and $B$ the choices so far in the current batch. All centers in $L\cup B$ count as covered. The remaining targets that candidate $i$ would newly cover are

$$
U_i=C_i\setminus\bigcup_{a\in L\cup B} C_a.
$$

### 2. Compute additive uncertainty before each new batch

For each target $j$, order all $m=|L|$ purchased images from nearest to farthest by the frozen BYOL Gaussian similarity. Call their observed labels $y_1,\ldots,y_m$. In a tie keep acquisition order. Temporarily hide the closest label, then draw $m$ times with replacement from the $m-1$ remaining images. Define $u_j$ as the probability that the nearest image in the draws has a class different from $y_1$. Calculate it exactly using backup rank $k$:

$$
b_k=\left(\frac{m-k}{m-1}\right)^m-\left(\frac{m-k-1}{m-1}\right)^m,
\qquad u_j=\sum_{k=1}^{m-1} b_k\,\mathbf 1[y_{k+1}\ne y_1].
$$

| Arm | Contribution of each newly covered target $j$ | Score of candidate $i$ |
|---|---:|---:|
| Original ProbCover | $1$ | $|U_i|$ |
| Additive ProbCover | $1+u_j$ | $\sum_{j\in U_i}(1+u_j)$ |

For example, two newly covered targets with uncertainties 0.25 and 0.75 contribute **2** to original ProbCover and **3** to additive ProbCover. Both give unit weight to every target for the first batch.

### 3. Query and evaluate

~~~text
Start empty. For each batch of 100:
    Compute weights using only previously purchased images and observed labels.
    Freeze weights throughout this batch.
    Mark all targets already covered by purchased centers.
    Repeat 100 times:
        For each eligible center, sum the weights of its newly covered targets.
        Select the largest score using the original ProbCover argmax/tie order.
        Mark its targets covered for the remaining selections.
    Buy one stored annotation for each selected image and append all 100 to L.
    Evaluate cosine 1NN and the matched 300-epoch MLP with every purchased annotation.
Repeat through 2,000 labels.
~~~

The separate **NPC acquisition weights** page uses Netta’s AUM-kept centers and released classifier. This page uses the original ProbCover authors’ selector and all acquired centers throughout.
