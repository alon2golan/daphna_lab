## Broadcast uncertainty experiment protocol

The methods share frozen CIFAR-100 BYOL features, the observed annotation pool, the original clean test labels and the first 100 MaxHerding purchases. The question is how to measure disagreement between two graph predictions and how to use it for the next batch.

### 1. Build the graph

Normalize each feature. Connect images $j,k$ whenever either is among the other's 13 nearest neighbors. Let $r_j$ be the distance to the 13th neighbor, floored at $10^{-6}$. An edge receives weight $K_{jk}=\exp[-\lVert z_j-z_k\rVert^2/\max(r_jr_k,10^{-10})]$.

### 2. Compute two predictions per image

Start each broadcast from the annotations purchased before this batch. Run the JS comparison's original three-step propagation. The first rule keeps broadcasting each purchased source's observed class. The second sends the observed class in step one and its current class probabilities in steps two and three. Both use the same graph, propagation schedule and 100 output classes.

| Method | Purchased annotations available to the two rules |
|---|---|
| Original broadcast JS | Both see every purchased annotation. |
| Split-label broadcast JS | A fixed, seeded permutation divides each batch into two groups of 50. Each rule sees its assigned group. Assignments persist across future batches. |

For the resulting class distributions $p_j,q_j$ compute

$$
h_j=(p_j+q_j)/2,\qquad u_j=\frac{D_{\mathrm{KL}}(p_j\Vert h_j)+D_{\mathrm{KL}}(q_j\Vert h_j)}{2\ln 2}.
$$

Two identical 50/50 cat–dog predictions give $u_j=0$. If one rule predicts cat with certainty and the other predicts dog with certainty, $u_j=1$.

### 3. Use the score in acquisition

~~~text
Start with the common first 100 purchases.
For each subsequent batch:
    Assign prior observations to the two views using the selected rule.
    Run the two original graph broadcasts and compute u[j] for each target.
    Herding: freeze weight[j] = 1 + u[j] for the batch.
        Greedily add the candidate with greatest weighted increase in Gaussian coverage.
        Update coverage after each selection until 100 images are chosen.
    Standalone: select the 100 unqueried images with the highest u[j].
    Read the selected annotations. Keep each arm's own growing acquisition history.
    Evaluate on clean test images at each measured budget through 2,000 labels.
~~~

For herding the increase in coverage at target $j$ is $\max(0,S_{ji}-c_j)$, with $S_{ji}=\exp(-\lVert z_j-z_i\rVert^2)$ and $c_j$ the best similarity to an already selected image. The standalone experiment evaluates cosine 1NN. The native herding readouts also include the original 300-epoch classifier where measured.
