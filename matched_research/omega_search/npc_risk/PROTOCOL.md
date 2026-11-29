# Bootstrap uncertainty in Netta’s NPC acquisition

Starting point is Shafir et al.'s ordinary NPC with AUM on the exact 45,000-row BYOL pool and original stored annotation vectors used by the published-controls run. Frozen radius 0.65, release commit 733651bb0943a96392895103eb2ffc4e99a7c7d1, empty initial labeled set, batches of 100, seed 0, native AUM detection and 500-epoch Framework 2 classifier. [Released NPC source](https://github.com/nettashafir/active_learning_with_label_noise/blob/733651bb0943a96392895103eb2ffc4e99a7c7d1/deep-al/pycls/al/npc.py)

For a target j, rank the k previously acquired, AUM-kept anchors by the original BYOL RBF similarity, equivalent to cosine ordering apart from ties. Only stored observed labels at those kept indices enter the score. The nearest anchor has observed label y1. Exclude it. For each backup rank r=1,…,k−1, its probability of becoming the closest anchor in k bootstrap draws with replacement from the k−1 backups is

    b_r = ((k−r)/(k−1))^k − ((k−r−1)/(k−1))^k
    u_j = sum_r b_r * indicator[backup label r differs from y1].

Weights are fixed during each 100-query batch. With fewer than two kept labels, use unit weights. The source code that computes the bootstrap risk and the similarity matrix are reused from the herding experiment. For each candidate i, use the native NPC edge list E of currently uncovered radius-ball targets and change only the sum of target contributions

    ordinary NPC:  score(i) = sum over edges (i,j) in E of 1
    risk only:     score(i) = sum over edges (i,j) in E of u_j
    additive:      score(i) = sum over edges (i,j) in E of 1+u_j.

If every eligible candidate has zero remaining weighted mass, the original uncovered target count is used to make that pick. Native eligibility, graph updates, strict-radius inclusion, center masking, random ties and RNG state, intra-round AUM, final AUM and classifier are retained. Released Weighted NPC is a separate control: it weights targets covered by suspected noisy centers according to the estimated clean fraction. The proposed weights instead use class disagreement among kept neighbors.

Verified before submission: running the original selector and its omega=1 intervention on the archive's 45,000-image graph and real RNG states reproduced **both ordered batches exactly** against the completed native CIFAR-100N run (the first 100 and next 100 using the observed AUM keep mask). The zero-weight fallback also reproduced native degrees. Native AUM's post-selection return was stubbed only in this CPU identity replay; its call occurs after all 100 selections. Production trajectories run actual AUM throughout.

Slurm array 32714126: indices 0–1 compare the risk-only score on human CIFAR-100N and symmetric 50%, 2–3 compare the additive score in the same order. Reference histories from 32713842. New artifacts at /cs/labs/daphna/tomn/projects/cifar100_npc_bootstrap_weight_45k_20261129/{risk_only,additive}/runs/CONDITION/npc/fits/BBBBB. Exported checkpoint metrics use the same 10,000 clean test targets, with all-observation cosine 1NN, AUM-kept cosine 1NN, and the released AUM-kept Framework 2 linear classifier. For claims about native NPC, prioritize its released classifier; all-observation 1NN measures acquisition under the same downstream rule as the herding experiments.

The array reservation was lowered in place to two CPUs per task; all computational thread limits are two. For one-batch diagnostics, fork_inputs.py extracts the native acquisition-order history, AUM keep mask and prefit RNG 100 queries before each primary endpoint. fork.py reuses the original selection and tie-breaking code, freezing that state for all three choices. It retains comparisons only if the stock CPU replay reproduces the observed next 100 native queries in exact order and matches the native all-label 1NN result. Each fork scores purchases, without an alternative AUM refit or classifier refit. These fork results are separate from the end-to-end trajectories in collect.py.
