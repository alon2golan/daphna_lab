# Use class evidence without waiting for the next batch to account for overlap

The first-class-weight trial improved ImageNet50's neural result over the geometry discount at several early budgets but hurt BYOL 1NN. The strongest fixed rule so far used every newly selected direction immediately. Keep its first 100 selections and replace only its denominator.

Let a labeled image i contribute (zᵢᵀ zⱼ)² toward its observed class. Set hⱼ to the largest class total. Let pⱼ sum the same squared overlap over every pending selection in this batch. Use ωⱼ = 1/(1+hⱼ+pⱼ). The count is an upper bound on any one class's support once the pending labels arrive. It discourages redundant images within each batch. On receiving the labels remove the reservations and recompute h. Compare against immediate discount, which uses all class totals instead of only the largest. The old batch leading-class arm uses a different first batch and serves as context only.

An exploratory safeguard uses only the first 100 observed labels. Predict each one from all the others using squared direction votes without its own contribution. Use the class rule if more than half are recovered correctly, otherwise retain the original immediate rule throughout. This is a post-hoc safeguard. The first-batch training diagnostics were seen before choosing it. The first batch has a different label-to-class ratio on CIFAR and ImageNet, which can explain differences in predictability. Report unconditional results as well. No selection by test budget or by dataset name.

Lock clean and official CIFAR-100N for all five banks before scoring. Evaluate raw cosine 1NN for all 20 budgets. Check the two arms on the validation set. Prioritize ImageNet50 MLP if the new rule beats all three main references on at least 10/14 clean 1NN budgets there. Reuse verified direct measurements for unchanged orders only. No test-time relabeling or classifier changes.

The pre-score SHA-256 of the 27-order manifest was 491fca23503f1e62ec7a9edb696b6794cc4e17d48e74421faae6d71173cdd911.

The same check was then frozen across all 49 conditions, including synthetic symmetric and asymmetric labels at 20, 30, 40 and 50 percent. Extension SHA-256 fd08fd87e7c478dcdd69231c5ee626b41067e58613fc08d2e7dca6ad414f09ad.

## Simpler explanation

On ImageNet50 the unweighted kernel with a different first batch beat the guarded method. One final control isolates this effect. Use exactly the initial 100 from immediate, then simply set the weight to one for all later selections. Evaluate on all 49 conditions. This is a 1NN control to ask whether label agreement adds information beyond removing the discount. It is reported even if it does better.

Five continuation digests were locked before scoring. Manifest SHA-256 9dc93f6deefe4035bc0129f9b612653b4926b82be3a2d1533e3a2d9fbbc03f9a.

After seeing its 1NN scores we selected the stop-after-100 control for an ImageNet50 MLP diagnostic. This is the only clean bank where the safeguard triggered. This control remains reported individually.
