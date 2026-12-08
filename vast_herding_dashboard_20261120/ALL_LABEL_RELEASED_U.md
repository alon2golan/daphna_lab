### Released U-Herding with one changed weight

An acquisition round chooses 100 images to label. Each image has a unit-length BYOL feature vector $z_i$. The two controls and candidate run inside the authors’ released selector on the same CIFAR-100 data.

1. **Buy the first 100.** Start with zero labeled images. Use the original selector, its 35,000-candidate cap and uniform weights. Call the labeled set $L$.
2. **Prepare the next round.** Sample the unlabeled candidates $S$ with the release’s rule and random seed. Use $R=L\cup S$. Fit and calibrate the usual classifier using labeled observations. Let $p_1(j)\ge p_2(j)$ be its two largest predicted class probabilities for image $j$. Set the kernel bandwidth $h$ to the smallest positive distance between two labeled images.
3. **Choose the target weight.** This is the single changed step. Every labeled target has weight zero. For each unlabeled $j\in S$, use one of these rules.

| Rule | Weight $\omega_j$ | Meaning |
|---|---|---|
| Published U-Herding | $1-[p_1(j)-p_2(j)]$ | Give more weight to uncertain predictions. |
| Matched unit control | $1$ | Give every sampled target equal weight. |
| Uncovered support | $H_R(j)=\sum_{t\in R}\mathbf 1[\lVert z_j-z_t\rVert<0.65]\,o_t$ | Count nearby targets that still lack a labeled neighbor. |

Here $o_t=1$ if all labeled images in $L$ are at distance at least 0.65 from $t$, and $o_t=0$ otherwise. The count includes $j$ itself when open. If all counts are zero, use unit weights. Freeze the weights for the batch.

4. **Choose 100 images greedily.** The release uses $K_{ij}=\exp(-\lVert z_i-z_j\rVert^2/h^2)$. For each target let $c_j$ be its best kernel similarity to a labeled image or an image already selected this round. Pick the candidate $i$ maximizing $\sum_{j\in S}\omega_j\max(0,K_{ij}-c_j)$, update $c_j\leftarrow\max(c_j,K_{ij})$, and repeat. Buy the 100 annotations, add them to $L$, then return to step 2.
5. **Evaluate.** Train the same 300-epoch classifier on all annotations. Also predict each clean test image’s class from its nearest labeled image. Compare identical budgets, features, head seeds, noise draws and test images. Report fixed CIFAR-100N human annotations separately.

**One decision.** Suppose candidate A improves only one target by 0.30 and candidate B improves only another by 0.20. The unit control picks A. Suppose the first target has one uncovered neighbor and the second has two. Their support-weighted gains are $1(0.30)=0.30$ and $2(0.20)=0.40$, so H picks B. If the original margin weights are 0.80 and 0.30, published U-Herding picks A with gains 0.24 and 0.06.

The difference from the original margin shows the effect of replacing uncertainty weighting. The difference from unit isolates the value of counting uncovered neighbors. [U-Herding paper](https://openreview.net/forum?id=UgPoHhYQ2U) · [Authors’ pinned code](https://github.com/BorealisAI/uherding/tree/75299cd2acaba2a47d5f5218f2b55c28f308aaf7)
