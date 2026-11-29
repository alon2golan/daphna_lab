## Signed auditing experiment protocol

Use the same released Noise-Aware ProbCover (NPC) runs in both arms. The pool $P$ contains all 50,000 CIFAR-100 training images with frozen 512-dimensional BYOL features. The test set has 10,000 held-out images. Seeds 74–76 each cover clean, symmetric 30/40/50%, and asymmetric 30/40/50% labels. Symmetric flips choose another class uniformly. Asymmetric flips go to the next class in the same superclass, wrapping back to the first class. [Netta’s paper](https://arxiv.org/html/2504.04506v1) · [Pinned release](https://github.com/nettashafir/active_learning_with_label_noise/tree/733651bb0943a96392895103eb2ffc4e99a7c7d1)

### 1. Acquire noisy labels with Netta’s NPC

Normalize each feature $x_i$ to $z_i=x_i/\|x_i\|_2$. ProbCover’s ball is $D_i=\{x\in P\mid \|z_i-z_x\|_2<0.65\}$. Let $K$ hold the labels kept by AUM in the previous round and $Q$ hold this round’s picks. The greedy gain of candidate $i$ is

$$
g_i = \left|D_i\setminus\bigcup_{j\in K\cup Q}D_j\right|.
$$

~~~text
L, K ← empty
for round = 1 to 20:
    Q ← empty
    repeat 100 times:
        choose i outside L and Q with greatest g[i], using the released seeded tie rule
        append i to Q
    obtain the observed noisy annotations for Q
    run the released internal NPC AUM refresh on L ∪ Q
    append Q to L
    a, K ← LOW_BUDGET_AUM(L, P minus L, observed labels)
    fit the released linear classifier on K for 500 epochs
    save the labels, a, K, and pre-fit state at B = 400, 800, 1200, 1600, 2000
~~~

The outer AUM keep set $K$ supplies the next round’s coverage centers and the classifier’s training rows. The run uses fixed radius, ordinary NPC, zero AUM momentum, and disabled noise dropout.

### 2. Compute Netta’s LowBudgetAUM scores

~~~text
LOW_BUDGET_AUM(L, U, labels):
    F ← uniform sample of ceil(|L| / 100) distinct images from U
    assign all F images to a fake 101st class
    fit the released 101-output linear detector on raw BYOL for 40 epochs
    record the assigned-class margin every time the detector sees an image
    a[i] ← mean recorded margin for each acquired or fake-class image i
    tau ← 80th percentile of a on the fake-class images F
    return a on L and the set of i in L with a[i] ≥ tau
~~~

With assigned label $y_i$ and detector logit $f_c^{(t)}(x_i)$ at training visit $t$, the margin average is

$$
a_i=\operatorname{mean}_t\left[f_{y_i}^{(t)}(x_i)-\max_{c\ne y_i}f_c^{(t)}(x_i)\right].
$$

### 3. Count graph votes for the signed score

Draw a directed edge from each training image to its 13 closest other training images by cosine similarity. Let $A$ be this binary adjacency matrix. A walk $x\to u\to v\to i$ follows three edges. Each such walk to acquired annotation $i$ contributes one vote to its observed class $\tilde y_i$ at $x$.

$$
w_{xi}=(A^3)_{xi},\qquad V_x(c)=\sum_{i\in L} w_{xi}\mathbf 1[\tilde y_i=c].
$$

The graph winner is $\arg\max_c V_x(c)$. Class ties use the lowest class index. To measure support from other annotations, drop all votes from $i$ and divide by the remaining vote count:

$$
q_x^{-i}(c)=\frac{V_x(c)-w_{xi}\mathbf 1[\tilde y_i=c]}{\sum_{j\in L\setminus\{i\}}w_{xj}}.
$$

### 4. Choose which labels to recheck

For each acquired annotation $i$, find the strongest rival $r_i$ to $\tilde y_i$ using the other annotations’ votes at $i$. The suspicion margin is $m_i=q_i^{-i}(r_i)-q_i^{-i}(\tilde y_i)$, with $m_i=0$ if no other labels vote at $i$.

~~~text
SIGNED_SCORES(L, U):
    for each i in acquisition order:
        find the best rival r[i] and the leave-one-out margin m[i]
        S[i] ← 0
        if m[i] > 0:
            for x in U that receives votes from i and at least one other label:
                old ← winner under the observed votes
                new ← winner after moving i's votes from its observed class to r[i]
                S[i] ← S[i] + m[i] × (peer_share[x, new] − peer_share[x, old])
    return S, m
~~~

The move is hypothetical and is evaluated separately for each annotation. A class change from 30% to 70% peer support adds $0.40$ before multiplication by $m_i$. The reverse contributes $-0.40$.

| Arm | Recheck rule with $R=B/10$ |
|---|---|
| LowBudgetAUM rechecks | Take the $R$ lowest saved AUM scores. Break ties by acquisition order. |
| Signed rechecks | Take the $R$ highest signed scores. Break ties by higher suspicion margin, then acquisition order. |

### 5. Apply clean answers and fit the same classifier

~~~text
for each seed, noise condition, and saved budget B:
    load the official NPC acquisition, original observed labels, and pre-fit state
    set R ← B / 10 and choose each arm's R requests before reading any answers
    for each arm:
        copy the observed labels and replace only its R requested labels with verified answers
        restore the common random state
        _, K_after ← LOW_BUDGET_AUM(L, P minus L, corrected labels)
        restore the archived classifier initialization, optimizer and sampling state
        train Netta's 500-epoch linear classifier on K_after with cross-entropy
        evaluate highest-logit predictions on the same 10,000 test images
    record Signed test accuracy − LowBudgetAUM test accuracy in percentage points
~~~

Canonical CIFAR-100 labels simulate perfect clean rechecks. Each budget starts from its original NPC trajectory. Both arms spend $B+R$ queries. The graph enters only the signed ranking in step 4. The accuracy views average the three paired seeds at each budget and noise condition. [Paired results and run provenance](https://github.com/alon2golan/daphna_lab/tree/a5d8fa1/matched_research/npc_signed_audit)
