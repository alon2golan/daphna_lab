# Local CIFAR-100 SimCLR confirmation

All 1,512 cosine 1NN evaluations finished. Each entry below compares the candidate to the strongest of MaxHerding, classifier-margin U-Herding, and unweighted fixed-radius ProbCover at the same budget and on the same observed labels. Symmetric and asymmetric entries pool four prespecified rates and two draws. A win is strictly positive. Gains are percentage points.

| Candidate | Clean | CIFAR-100N human | Symmetric 20–50% | Asymmetric 20–50% |
| --- | --- | --- | --- | --- |
| Graph variance MaxHerding | 11/14, +0.96 | 10/14, +0.46 | 88/112, +0.69 | 48/112, −0.32 |
| Graph variance ProbCover | 12/14, +1.02 | 9/14, +0.22 | 73/112, +0.16 | 48/112, −0.28 |

Against their own unchanged unit-weight parent, graph variance MaxHerding gains +1.57 pp clean and +0.88 pp human. The corresponding ProbCover gains are +1.06 pp and +1.46 pp. A stronger parent-only result does not establish an advantage over the other selectors.

The four-budget native MLP screen is weaker. Clean means against the strongest of all three original controls are +0.01 pp for Gaussian and +0.15 pp for ProbCover. Human means are +0.46 and −0.10 pp. None qualifies at the +0.50 pp threshold in these two regimes. The original classifier, holdout, seed, and test set are shared by all arms. The clean first 100 native U labels and ordered global image IDs exactly match MaxHerding's, enabling exact reuse of that fit.

This is a fresh 5,000-row eligible subset with independent synthetic draws, sharing the official images, checkpoint and human labels with the broader project. All 25 million fixed-radius pairwise decisions and all 1,400 baseline MaxHerding choices were independently replayed. [Full protocol](PROTOCOL.md)
