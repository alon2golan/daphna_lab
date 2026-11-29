# Two 40,000-image confirmations

The primary question is whether the full-pool human-label result survives changing the eligible images. For each of the frozen seeds 20261207 and 20261208, sample 40,000 of the original 45,000 eligible CIFAR-100 training images without replacement. Sort the resulting native row IDs to preserve the original tie-break. All three arms share the first 100 native MaxHerding picks on that subpool. Their acquisition weights are 1, 1+u, and u, where u is the original conditional bootstrap disagreement. A zero-everywhere u falls back to uniform weighting. Evaluate native cosine 1NN on the same clean CIFAR-100 test set after each purchase of 100 annotations, up to 2,000.

**Primary endpoint.** On CIFAR-100N, average the paired 1NN percentage-point differences at 400, 800, 1,200, 1,600, and 2,000. The candidate must exceed MaxHerding by more than one point on average and exceed the matched 1+u control in **each** subpool. Report budget-by-budget differences and win counts. The clean and synthetic 20%, 30%, and 50% symmetric/asymmetric comparisons are secondary. No tuning uses the new outcomes.

The two pools share 35,576 of their 40,000 images (88.94%). Both share the fixed human annotations, archived synthetic noise vectors, feature bank and clean test set. This checks sensitivity to the eligible population. A replicated human-noise draw would require new annotations.

Array `32713501` uses two CPU workers. Its study folder is `sparse/replication_40000/<seed>/` on the cluster. Each split first verifies all 100 new choices and marginal gains on one later native dense human-risk acquisition at 400→500 labels. Every condition has its own MaxHerding observed labels and predictions, while MaxHerding reuses the identical label-independent indices within each split.

Run `python3 collect_replications.py replication_40000 replication_paired.csv` from the cluster study folder. Each exported row contains the three absolute 1NN accuracies and both paired differences for one budget, condition, and seed.
