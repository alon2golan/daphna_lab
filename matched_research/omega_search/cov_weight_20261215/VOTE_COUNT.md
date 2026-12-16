# Which class had more chances to vote?

Highly typical choices can leave classes very uneven. At 300–1,400 labels the previous immediate discount has an average effective class count of 80.9 on clean BYOL and 77.1 on SimCLR, versus 91.8 and 89.8 for original MaxHerding, respectively (class_audit.csv). This descriptive check uses existing labels. The new selector only sees the observations actually returned at the end of each batch.

Control is [feature votes with discount](EVIDENCE_RESULTS.md). Given C classes, n labeled images, n_c of observed class c and r=n/C, use the same per-label positive squared cosines. Keep the exact three-ball shared kernel, first 100, all labels, direction discount and evaluation. Change one part of the target weight.

1. **Class means**. Divide every vote of class c by n_c, so total is a sample mean. Divide the sum of its individual squared votes by n_c². An unseen class still casts zero.
2. **Smoothed class means**. Divide every vote instead by n_c+r. Interpret this as adding one average class worth of zero votes to each class. This limits the influence of a single unusual image.
3. **Leading class discount**. Keep the old vote margin exactly. Multiply the old weight by 2r/(n_h+r), where h won the old class vote. If there is no evidence keep the old weight. This tests changing the final discount instead of the margin. A class with the average count has multiplier one, a class with three times that count has half.

Class weighting and smoothing are established ideas. Test the new usage inside the vote uncertainty rule and distinguish performance of its parent kernel from performance of these changes. Prior PC inverse observed counts and class quotas affected different objectives. Before test, pick the rule with the highest worst-bank joint validation change vs. the existing product, as in [vote space](VOTE_SPACE.md). Advance to neural and synthetic evaluation only if all three joint gains are positive. Score every 1NN pilot including the separate official human labels. Retain earlier controls and test splits. This is exploratory on previously examined banks.

SHA-256 of the 15 frozen paths before test scoring is 24fd8ea1cf8cbca707ceb2284fadcdb895af2e74856cd8533738dc51344d9f4f. The best worst-bank result is the leader discount, with +0.047 on BYOL, +0.129 on SimCLR and −0.068 on ImageNet50. No rule improved the validation mean everywhere. Stop all three after the paired 1NN pilot.
