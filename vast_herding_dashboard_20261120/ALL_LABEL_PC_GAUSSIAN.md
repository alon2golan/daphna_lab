### Start all three rules with published ProbCover

1. Embed every image as a unit-length BYOL vector $z_i$. Define $B(i)=\{t:\lVert z_i-z_t\rVert<0.65\}$, including $i$ itself. Published ProbCover greedily picks the image whose ball contains the most still-uncovered images, marks that ball covered and repeats. Use its exact first 100 labeled images in all three arms.
2. Let $C$ contain previous labeled images and images already selected in the current batch. At target $j$, count its still-uncovered neighbors, $H_j(C)=\sum_{t\in B(j)}\mathbf1[B(t)\cap C=\varnothing]$. Define Gaussian similarity $K_{ij}=\exp(-\lVert z_i-z_j\rVert^2)$ and current best similarity $c_j=\max_{k\in C}K_{kj}$.
3. **Change how the next image is chosen.** Apply the selected row below, buy no labels during the 100 greedy choices, and after each choice add the winner to $C$ and update $c_j$.

| Rule | Score of candidate $i$ | When its counts refresh |
|---|---|---|
| Paper ProbCover | $H_i(C)$ | After every choice |
| Per-choice Gaussian H | $\sum_j H_j(C)\max(0,K_{ij}-c_j)$ | After every choice |
| Frozen Gaussian H | $\sum_j H_j(C_{\rm start})\max(0,K_{ij}-c_j)$ | Once at the beginning of the batch |

4. Buy ordinary annotations for all 100 chosen images. Repeat. For evaluation, train the same 300-epoch neural classifier on every labeled image, and separately evaluate cosine 1NN on the same original test images. All arms share annotation draws including the official CIFAR-100N vector.

**Example.** Imagine one previously labeled image and four candidates A–D. In this example they lie on a unit circle at angles 0, 0.8, 1.4, 1.8 and 2.0 radians. Their four respective uncovered-neighbor counts are 2, 4, 3 and 3. ProbCover picks B. Substituting the same five vectors into the Gaussian score gives A–D gains of 4.57, 7.80, 8.10 and 7.51. Both Gaussian rules pick C first. For the next pick, per-choice H updates which neighbors remain open. Frozen H keeps its original counts until the next batch.

Compare **per-choice H vs. paper** to test replacing the selection score. Compare **per-choice vs. frozen H** to isolate when the counts refresh. Comparing a Gaussian arm with the matching MaxHerding-first arm isolates the first 100 labeled images. Fast vote-k gives nearby examples discounted votes and directly selects the highest vote total. These Gaussian arms use uncovered votes to weight each target’s improvement in similarity. [ProbCover](https://arxiv.org/abs/2205.11320) · [Fast vote-k](https://openreview.net/pdf?id=qY1hlv7gwg)
