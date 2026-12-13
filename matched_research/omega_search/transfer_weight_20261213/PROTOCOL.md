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

## Synthetic noise transfer

The same shared regret factor improved each of six matched clean parent comparisons. There were three early losses on ImageNet50 with MaxHerding, and the historical ProbCover radius is poor on that bank. Extend the weight unchanged to all four rates of symmetric noise and all four rates of asymmetric noise on both parents and all three banks. No noise-rate input, calibration on the test data, clean rechecks or dropping labels. Keep paired CIFAR-100N distinct, already covered by the full-curve jobs. Record the same 100, 400, 800, 1400 MLP checkpoints first, every 100 for cosine 1NN. Each noise assessment has four rates, three post-initialization budgets and the 100-label tie at each rate. Require majority gains in at least three of four rates with positive mean for a promising noise family, then evaluate all remaining MLP budgets. Advancement concerns a weight with its parent. Evaluate the stronger reference claim separately.

## Robustness to the parent implementation

The 0.65-radius ImageNet50 ProbCover baseline is weak. Test the same shared regret weight with each parent's own training-only purity calibration. Use the largest radius achieving at least 95% pure pseudo-labeled balls from the frozen [calibration](../matched_radius_20261212/PROTOCOL.md). Use 0.50 on each CIFAR bank and reuse the identical ImageNet50 0.65 order. Separately complete the historical test-chosen 0.60 and 0.85 comparisons, with the 0.65 SimCLR order unchanged. These latter results remain exploratory. Compare the same radius in each pair.

In a third parent, use the authors' actual released adaptive U-Herding implementation. Keep its initial subset, labeled history, sampled candidate set, adaptive bandwidth, MLP, temperature, greedy computation and all training settings. Replace only its margin target weight by the product of shared coverage and prototype regret. Both the overlap and the 13 nearest peers use the current selector's target pool, including labeled images, as in the full-pool runs. For the released code this is the labeled set plus the author's candidate subsample. Preserve the exact kernel entries for overlap. Use the same frozen prototype classifier learned on this arm's labels. Only the target weights are frozen within a batch. Verify identity substitution, check first-batch memberships, compare every prefix to the released baseline and keep all reference comparisons. Score the same four clean and CIFAR-100N checkpoints first. Add the remaining budgets for a promising result. Do not treat improved 0.65 ProbCover counts as evidence of improvement at every radius.

## New encoders

Freeze the shared regret weight and all hyperparameters before collecting any of its results on CIFAR-100 Barlow Twins and MoCo v2+. Do not pick a different weight on these banks. Evaluate both kernels in each bank under clean and human labels. Verify all three reference histories against the original exported memberships, replay unit kernels, match their initial selections and use the original 300-epoch classifier. Check the full set of budgets, including 100. Count every tie and report both the average and strict wins. These are transfer tests to other feature representations of the same CIFAR-100 images. They do not create new datasets.

A secondary hypothesis motivated by the three original feature banks is to select the parent once by training geometry. If at least half the eligible targets have a different image inside radius 0.65, use ProbCover. Otherwise use MaxHerding. For that branch of the analysis, apply exactly the same shared regret weight on either side. Report the choice and never take a per-budget maximum of candidates. This heuristic was chosen after observing the initial three banks and is exploratory there.

## One direct vote for the image itself

Shared regret scored well with both original parents but missed early ImageNet50 budgets. If none of a target's neighbors can benefit, shared regret gives it a zero vote, regardless of how likely the classifier is to be wrong. Add the target as one of 14 possible beneficiaries. This produces two separate ablations without any new fitted parameter.

Let k=13, S the probability of co-coverage, R prototype regret and u the background-adjusted two-class uncertainty. For a uniformly sampled center and similarity threshold that helps j, the expected number of its other k neighbors helped by this same choice is k S. Hence

* Own regret gives the image a vote R, the same as a neighbor. Use (R + k S R)/(k+1).
* Direct uncertainty gives the image a vote u from the classifier, keeping k S R. Use (u + k S R)/(k+1).

A constant denominator changes no ranking. ProbCover and MaxHerding use identical formulas and their original gains. Check only the direct term against shared regret, then its choice against own regret. Leave q's 13 votes unchanged. Keep the original shared-factor fallback when all factors vanish. Screen clean and CIFAR-100N at the same budgets before expanding. Compare to the original parents, the best references, and both components separately.
