# Which nearby examples answer the same question?

Change only the redundancy term m of Calibrated margin. This is an acquisition test. The classifier that evaluates a chosen set, training pool, K, first 100, uncertainty u, observed labels, annotation order, batch size, immediate coverage updates, and test protocol are unchanged. Do not use class labels of waiting images.

At each reveal fit exactly the same classifier. Let a and b be the predicted winner and runner-up, refreshed over the entire training pool including selected images. For an image j let d_j=(e_a−e_b)/√2 where e is a class indicator. This is the normalized gradient of the top-two logit gap with its two indices fixed. For a linear proxy on unit graph features z, the normalized weight gradient would be z_j d_j^T. Its squared alignment with example s is (z_s⋅z_j)²(d_s⋅d_j)². It is a proxy for redundancy, not the gradient of our neural network. The idea of diversity among gradients is established in [BADGE](https://arxiv.org/abs/1906.03671). We test this particular use in a coverage weight. No priority claim.

    m_j = sum over all already selected s of (z_s⋅z_j)² r_sj
    omega_j = u_j / (1+m_j)

* Parent uses r=1. Reuse all five verified Calibrated margin orders.
* Class pair (primary) uses r=(d_s⋅d_j)². The same two classes, even reversed, count 1. Sharing just one counts 1/4. Unrelated pairs count 0.
* Winner only (control) uses r=1 if predictions have the same winner, otherwise 0.

Use parent r=1 and u=1 for the first 100. Rebuild m from all selected examples after every reveal. Within a batch freeze predictions and add a term immediately for each choice. Example with a single earlier neighbor, squared similarity .8, u=.9, and cat versus dog at the target. The parent weight is .5. For dog versus duck at the earlier example the class pair weight is .75 and the winner-only weight is .9.

Use the SCARCE.md evaluation plan, including clean CIFAR-100 BYOL and SimCLR, separately paired official CIFAR-100N on both banks, and clean ImageNet50 BYOL. Freeze orders before evaluation. Primary outcome is paired accuracy across 100 to 1,400 labels against parent and strongest reference at each budget. Include shared first batch in denominators. Single seed, previously inspected benchmarks. No extra tuning.

## Interpretation

The [paired tables](SCARCE.md) separate improvement over the acquisition parent and improvement over the strongest reference. Clean SimCLR with Winner only gained +1.11 points with MLP in 12/14 wins against the strongest. Only +0.21 of this gain is incremental over the parent (10/14). The same comparison against the strongest on BYOL was 3/14 with −0.28 and on ImageNet50 3/14 with −0.43. The simple explanation that nearby selections are redundant only if the class predictions match did not generalize.

For fixed human labels, Class pair beat the strongest MLP reference 13/14 on CIFAR-100N BYOL (+1.09) and 9/14 on SimCLR (+0.34). On those same labels with 1NN the outcomes were 6/14 (−0.06) and 4/14 (+0.02). At 1,400 labels, Class pair changed 479 BYOL and 443 SimCLR images relative to Calibrated margin. These gains reflect new acquisition paths. No evaluator was changed.

See [the noise screen](SCARCE_NOISE.md) for the independent 20% and 50% synthetic comparisons. These use previously explored data. They cannot establish novelty or a state-of-the-art result.
