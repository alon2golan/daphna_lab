# Can one acquisition weight help both coverage methods?

Start from the same method-specific first 100 images. At the start of each new batch calculate one weight per target from training data. For each choice i use sum_j w_j max(0, K_ij − C_j), where C_j is the largest similarity among centers already selected including this batch. Update C after each pick. Reveal ordinary annotations only after 100 picks. Retain every annotation. The parent uses w=1. ProbCover uses binary balls at the original 0.65 radius. Full-pool MaxHerding uses exp(−squared distance) on unit embeddings with h=1. Separate comparisons against classifier-weighted full-pool U-Herding and the released implementation. No change of evaluation method.

## Archived orders and new measurements

Freeze four paired rules from the preceding screen. Discount isolated coverage improvements with S, the probability a uniformly chosen improving center and threshold for target j would also improve a random one of its 13 neighbors at that threshold. See [the exact reduction to binary balls](../shared_threshold_20261212/PROTOCOL.md). Let p be the calibrated acquisition MLP and q the histogram of local prototype predictions at these neighbors. With p1 ≥ p2 ≥ ... and r the mean probability after the first two classes, the weights are

* Shared margin (rawjoint) = S (1 − p1 + p2). Primary simple transfer check.
* Shared adjusted margin (joint) = S 2(p2 − r)/(p1 + p2 − 2r). Use uncertainty 1 in case of a uniform posterior.
* Prototype regret (regret) = max(q) − p·q.
* Shared prototype regret (cross) = S (max(q) − p·q).

These are exploratory choices after reading 100, 400, 800 and 1400 results and part of some full curves. Score all remaining checkpoints from the frozen acquisition histories in isolated directories. Preserve and check all existing scores. Separately report the ten budgets outside the screen. Each arm keeps its own labeled history, the same features, annotation hash, classifier seed 0, 300-epoch MLP and clean test labels. Check the pinned CIFAR-100N fine-label vector and all 50,000 clean labels before subsetting, report human separately. No training from test data. Tune no hyperparameters. Keep the exploratory test-chosen radii from the previous study separate.

## Criteria

Report strict wins, ties and mean percentage point gain for each parent independently on CIFAR-100 BYOL, CIFAR-100 SimCLR and ImageNet50 BYOL. Treat ties as ties, including the first batch. Improving both means the same weight improves the accuracy of each of six method and bank pairs on a majority of budgets with positive mean. For a strong result target 12 of 14 and +0.50 pp in every pair. For the stronger benchmark claim require a single method to clear 12 of 14 and +0.50 pp over the per-budget best of MaxHerding, full-pool U-Herding and ProbCover on each bank, or the same weight with a parent chosen by an explicit training-only criterion. For noisy claims also check rates 20,30,40,50 within each family. Show the wider panel separately. No choosing a different method at each budget. No SOTA claim from a single seed. A method that works on clean labels can qualify independently of noisy labels.

## Transfer of the two-draw weight

Use adjusted top-two ambiguity u as above. Compare u, g = 1 − (1−u)² and Sg. The first change counts a potential ambiguity in either of two independent draws. It also equals twice the binary Gini impurity after subtracting a common background and renormalizing the top two probabilities. Relative to u, this gives more credit to moderate ambiguities. The second change uses shared coverage. Compare Sg with g and Su separately. This tests transfer of [an earlier ImageNet50-only screen](../two_draws_20261212/PROTOCOL.md) and a new combination. Neither Gini impurity nor margin sampling is new.

Screen both kernels on all three banks and paired human labels for each CIFAR bank. Reuse the original four ImageNet50 scores for plain g with MaxHerding and extend to 14, including the separate released U-Herding ablation. Finish the original linear PC controls at the same ImageNet50 checkpoints. One protocol and the same gates as above.

## Matched re-evaluation

Previous CIFAR evaluator reruns found [small deviations from the archive](../classifier_seeds_20261212/PROTOCOL.md). Keep those historical comparisons as exploratory. Refit the MaxHerding, ProbCover, full-pool U-Herding, shared margin and shared regret histories together, with evaluation seeds 0, 1, 2. Use 100 as a first-batch identity control and 300, 700, 1100 as an evenly spaced check outside the four selection-screen checkpoints. Some of those original seed-zero scores are already known. Use the exact same process and GPU per bank, condition and seed. Confirm membership hashes against every order, verify the U-Herding replay equals the archived original order, and preserve the clean test labels. Validate the CIFAR-100N full training vector before taking eligible rows. Save prediction hashes. This measures classifier sensitivity on fixed orders, without creating three independent active learning runs. No paired comparison will mix the historical and fresh scores. Keep the released adaptive U-Herding as a separate benchmark in the archive table.
