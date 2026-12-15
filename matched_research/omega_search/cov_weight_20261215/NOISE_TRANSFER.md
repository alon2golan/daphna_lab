# Can disputed targets help across feature banks?

First replay the existing closer-disagreement rule. Then change just its target weight. Freeze the protocol before scoring the new trajectories. Both use the first 100 labels of ordinary ProbCover at the fixed clean-sweep radius. CIFAR-100 BYOL, SimCLR, MoCo v2+, Barlow Twins and ImageNet50 BYOL use 0.60, 0.65, 0.625, 0.65 and 0.825 respectively. These radii reuse earlier test sweeps. No noise-specific tuning. Check the original SimCLR order against the previous run at every step. Use the same 20 budgets, draw and all noisy labels. Use only observed annotations in acquisition. The fixed human vector is checked against each full training bank before indexing. All CIFAR trials include this separate condition.

A target j can vote for a candidate i if it is inside the ball and closer to j than any currently labeled image. Select 100 images greedily, crediting each target once within the batch. Labeled images are ineligible. Use all labeled features to construct unit class means. Let q be the fraction of the target's 13 closest other training images whose closest class mean agrees with the current nearest labeled image's annotation. The existing disagreement weight is 1−q.

An incoming annotation may also be wrong. Use the observed agreement a between each labeled image and its closest other labeled image. If these pairs share a true class and labels have independent symmetric corruption, a = p² + (1−p)²/(C−1) with p the probability of a correct label and C the known class count. Solve for the root above chance, p = (1+sqrt(max(0,(C−1)(Ca−1))))/C. Compare the positive estimated improvement [p−q]₊ with 1−q. The same class assumption is approximate and can underestimate reliability, especially early. The calculation is a heuristic for other noise types. No clean labels or supplied rate enter p. When all remaining votes are zero, both methods use the same fallback. No label filtering or reannotation.

Primary score is clean-test 1NN with all selected labels, reported separately for symmetric and asymmetric noise at 20, 30, 40 and 50%, clean labels, and human noise. Use the first 14 budgets. Compare against the exact matched ProbCover, the strongest of the three including the stronger fixed radii, and the expanded comparison including NPC, released U when available and the Fermat controls. Also report NPC alone to show when retaining all the noisy labels hurts. Judge the change by paired gains against the original disagreement method. A strong lead needs at least 12/14 wins and +0.5 pp per bank and rate, including CIFAR BYOL and SimCLR and ImageNet50. Budget 100 is always the same choice as matched ProbCover. Do not count ties as wins. Confirm promising results with additional draws and a second classifier before making broader claims.

## Results

Each condition has 14 paired checkpoints per bank. The 100-label point ties the matched ProbCover by design. A stricter comparison uses the best score at each budget across MaxHerding, full-pool U-Herding and ProbCover at its original, previous and finer clean-tuned fixed radii. See [radius checks](GRID.md) for the distinction between matched and stronger controls.

| Rule vs. strongest three, 1NN | Symmetric 20–50% | Asymmetric 20–50% | CIFAR-100N | Clean |
|---|---:|---:|---:|---:|
| Disagreement | 239/280 +3.55 | 195/280 +1.20 | 48/56 +1.42 | 4/70 −1.72 |
| Reliability | 218/280 +2.81 | 200/280 +1.05 | 39/56 +0.88 | 3/70 −1.89 |
| [Smoothed votes](NEIGHBOR_RADIUS.md) | 246/280 +3.52 | 200/280 +1.29 | 48/56 +1.40 | 2/70 −1.72 |
| Expanded ball | 184/280 +0.65 | 57/280 −1.58 | 5/56 −1.80 | 2/70 −4.13 |
| Peers only | 173/280 +0.53 | 75/280 −1.28 | 6/56 −2.03 | 1/70 −4.29 |

Gains are mean percentage points over all checkpoints including ties and losses. The reliability correction loses 0.74 pp directly to disagreement under symmetric noise. On CIFAR BYOL that loss reaches 2.29 pp. The SOTA test fails. Disagreement wins 91/280 against Netta’s NPC under symmetric noise (−0.61 pp) and 66/280 (−3.53) against the expanded set including NPC, released U where available and the six Fermat checks. NPC uses the original retained set for its 1NN evaluation. This panel does not evaluate the released NPC linear classifier. All synthetic conditions here have a single noise realization. Repeated checkpoints are correlated.

## Reproduction

Run noise_transfer.py followed by neighbor_radius.py with arguments byol simclr moco barlow imagenet50. The original SimCLR disagreement orders match their archived membership digests at all 200 checkpoints. The new directed implementation replays the symmetric original on all five banks, comparing all 2,000 selected indices in each condition. Run test_noise_transfer.py for the dense tiny cases. Run closer_gap.py for the [two gap weights](CLOSER_GAP.md) with the same arguments. Then run noise_report.py for the raw scores, order checks and all paired statistics, saved in noise_comparison.csv and noise_scores.csv. Reference rows come from the same fixed feature banks, eligibility lists and annotation digests. Follow the same pinned local feature setup as the [five-bank study](TRANSFER.md).
