## Graph votes experiment protocol

All four methods use the released Noise-Aware ProbCover (NPC) trajectory on CIFAR-100 BYOL. Each starts with zero acquired labels. It can see the features of the 50,000 training images and gets observed annotations only when it buys them. All four methods spend zero clean rechecks. Ground-truth test labels are used to score predictions on 10,000 held-out images. [Netta’s paper](https://arxiv.org/html/2504.04506v1) · [Pinned release](https://github.com/nettashafir/active_learning_with_label_noise/tree/733651bb0943a96392895103eb2ffc4e99a7c7d1)

| Method | Images whose observed labels it uses | How it predicts |
|---|---|---|
| Released NPC | The original LowBudgetAUM keep set $K$ | Fit Netta’s linear classifier |
| Cosine 1NN | The same set $K$ | Copy the observed label of the single closest kept image |
| Raw six-hop | The original set $K$ | Count six-hop votes with unit weights |
| **AUM-rank six-hop** | The original set $K$ | Count the same walks and weight each source by its AUM rank |

### 1. Acquire labels with Netta’s NPC

Let $x_i$ be the raw BYOL feature, $z_i=x_i/\|x_i\|_2$ its normalized version, and $\tilde y_i$ its observed label when acquired. On normalized features, define the ProbCover ball $D_i=\{j\in P\mid \|z_i-z_j\|_2<0.65\}$ for training pool $P$. At each pick, score the points that candidate $i$ would cover for the first time:

$$
g_i=\left|D_i\setminus\bigcup_{j\in K\cup Q} D_j\right|.
$$

Here $K$ is the previous round’s AUM-kept set and $Q$ holds the new picks in the current round.

~~~text
L, K ← empty
U ← all training images
for round = 1 to 20:
    Q ← empty
    repeat 100 times:
        choose i in U outside Q with highest g[i], using the released seeded tie rule
        append i to Q
    obtain the observed annotations for Q
    run the release's internal NPC AUM refresh on L ∪ Q and U minus Q
    append Q to L and remove Q from U
    a, K ← LOW_BUDGET_AUM(L, U, observed labels)
    fit the released predictor on K and save the checkpoint inputs at the measured budgets
~~~

The outer $K$ supplies the centers for the next acquisition round. The fixed-radius configuration uses zero AUM momentum and disables noise dropout. The measured budgets are 400, 800, 1,200, 1,600 and 2,000 labels.

### 2. Compute AUM and the reference classifier

~~~text
LOW_BUDGET_AUM(L, U, labels):
    F ← draw ceil(|L| / 100) distinct images uniformly from U
    assign the images in F a fake 101st class
    fit the released 101-output linear model for 40 epochs on raw BYOL
    record the assigned-class logit minus the strongest rival logit at every visit
    a[i] ← average recorded margin of each acquired or fake-class image
    tau ← 80th percentile of a on F
    K ← acquired images with a[i] ≥ tau
    return a on L and K
~~~

With assigned label $y_i$ and raw classifier scores $f_c^{(t)}(x_i)$, the margin average is

$$
a_i=\operatorname{mean}_t\left[f_{y_i}^{(t)}(x_i)-\max_{c\ne y_i}f_c^{(t)}(x_i)\right].
$$

The detector uses cross-entropy and SGD with batch size 64, learning rate 0.1, Nesterov momentum 0.9, and weight decay $10^{-4}$. For the reference classifier, fit $f(x)=Wx+b$ on raw BYOL using each retained image’s observed label. Train for 500 epochs with batch size 100, Nesterov SGD with momentum 0.9, weight decay 0.0003, and cosine learning rate from 0.025. Predict $\arg\max_c f_c(x)$ on each test image.

### 3. Graph votes · change how the test prediction is made

Use the original AUM keep set $K$. In the training graph, each image points to its 13 nearest **other training images** by cosine similarity. This gives a binary adjacency matrix $A$. Each test image points to its 13 nearest training images, giving $T$. A test starts with one edge into training, then follows five training edges. Each route to a retained annotation $i$ is one vote for its observed class:

$$
h_i(x)=(TA^5)_{xi},\qquad K_c=\{i\in K\mid \tilde y_i=c\}.
$$

~~~text
GRAPH_PREDICT(K, a, method):
    build A on training features and T from test features into training
    for each observed class c represented in K:
        K_c ← retained images with observed label c
        for each i in K_c:
            r[i] ← zero-based AUM midrank within K_c, lowest AUM first
            if method is raw:  omega[i] ← 1
            if method is rank: omega[i] ← 0.5 + (r[i] + 0.5) / |K_c|
    for each test image x:
        score[c] ← sum over i in K_c of omega[i] × h_i(x), or 0 if K_c is empty
        predict the class with largest score, breaking ties by smallest class index
~~~

The AUM weight averages one within each class. For example, two cat annotations with different AUM scores get weights 0.75 and 1.25. A sole dog annotation gets weight 1. If a test image reaches them by 6, 1, and 6 walks, raw votes give cat 7 and dog 6. AUM-rank votes give cat $6(0.75)+1(1.25)=5.75$ and dog 6. The comparison with raw six-hop isolates the AUM weight. The comparison with released NPC measures the full predictor replacement.

### 4. Cosine 1NN reference · predict with one kept image

For each test image $x$, search the entire original AUM keep set $K$ for the single largest cosine similarity. Take that image’s observed label as the prediction.

$$
i^*(x)=\arg\max_{i\in K} z_x^{\mathsf T}z_i,\qquad \hat y(x)=\tilde y_{i^*(x)}.
$$

~~~text
COSINE_1NN(K):
    normalize the BYOL features for retained and test images
    for each test image x:
        find the retained image i with the largest dot product with x
        break exact ties by earliest acquisition order
        predict i's observed label
~~~

This predictor spends the same acquisition budget and uses the same observed label set as both graph votes. The 1NN comparison measures the effect of using votes from longer walks instead of one direct neighbor.

### 5. Compare paired results

**Graph votes** uses the fresh confirmation seeds 74–76. Every comparison pairs the same noise draw, budget, and seed across the four methods. Conditions are clean, symmetric 30/40/50%, and asymmetric 30/40/50%. An asymmetric flip goes to the next class in the same superclass and wraps back to the first class. Accuracy curves show three-seed means. The relative view subtracts the chosen reference within each setting and reports percentage points. [Graph confirmation protocol and results](https://github.com/alon2golan/daphna_lab/tree/a5d8fa1/matched_research/rank_confirm)
