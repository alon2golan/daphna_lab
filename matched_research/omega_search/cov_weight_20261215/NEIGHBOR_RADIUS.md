# Give isolated targets a voice

At the best clean ProbCover cutoff roughly 44% of images on CIFAR BYOL and 45% on SimCLR have only themselves in the ball. Each can vote only for itself. The five-bank noise experiment suggests disagreement has a larger gain on banks with fewer isolated images. This observation is exploratory.

Keep exactly the first 100 ProbCover choices, the disagreement score, current labels, tie-breaking, 100-image batches, classifier and eligibility test from NOISE_TRANSFER.md. Change just the radius of each target after the first batch. The primary version uses the union of the original ball and the 13 nearest neighbors plus self (floor). The ablation replaces the ball with the neighbor set (peers). Thirteen is the previously frozen peer count. At fixed batch start, targets credit any candidate inside this set strictly closer than their nearest labeled image, once per batch. For directed neighborhoods, update the score of every candidate containing the newly won target, regardless of whether this target is a candidate in the reverse direction. Only the first batch sees no labels.

As a weight-only control, keep the original ball. For an image represented by a very small ball, not all disputed targets can contribute to covering other images. Replace its disagreement by the average disagreement over its 13 peers and itself. Test the transfer of this vote smoothing separately (smooth). This changes omega only. Do not combine it with the radius change. Replay all fixed orders before comparison. Use all conditions, splits, thresholds, stronger rivals and the separate aligned fixed human labels from NOISE_TRANSFER.md.

## Cross-classifier check

Smoothed votes increased strict wins over the main controls with 1NN. Its mean advantage over unsmoothed disagreement was almost zero. Check whether either consistently improves the lab's unchanged 300-epoch CPU MLP. Use both rules, MaxHerding, full-pool U-Herding and exact radius-matched ProbCover at 400, 800 and 1,400 labels on both endpoints of the symmetric range (20% and 50%). Independently include the fixed human condition. Keep CPU fits and 1NN distinct, no averaging between classifiers. Use the same memberships, seed, validation set and test targets. These 210 fits are a screen.

## Five-bank 1NN results

The [full comparison](NOISE_TRANSFER.md) shows that extending the ball to include all 13 peers was harmful. Under symmetric noise, expanding the ball loses 6.62 pp relative to disagreement on CIFAR BYOL. Replacing the ball loses 7.41 pp. Smoothed votes changes the best-of-three result by only −0.03 pp on average but adds seven strict wins. Against disagreement itself it wins 132/280. There is no convincing gain from the extra smoothing.

| Symmetric 20–50% | Smoothing vs. matched ProbCover | vs. strongest three | vs. NPC | vs. all controls |
|---|---:|---:|---:|---:|
| CIFAR-100 BYOL | 52/56 +4.54 | 44/56 +2.29 | 0/56 −7.14 | 0/56 −7.24 |
| CIFAR-100 SimCLR | 49/56 +2.51 | 49/56 +2.42 | 4/56 −6.49 | 2/56 −6.68 |
| CIFAR-100 MoCo | 52/56 +4.31 | 52/56 +4.15 | 8/56 −5.57 | 4/56 −5.95 |
| CIFAR-100 Barlow Twins | 52/56 +3.24 | 49/56 +2.93 | 26/56 +0.38 | 14/56 −2.15 |
| ImageNet50 BYOL | 52/56 +6.82 | 52/56 +5.80 | 54/56 +15.60 | 49/56 +4.17 |

On ImageNet50, smoothing beats the expanded reference set in 12, 12, 13 and 12 of 14 budgets at 20, 30, 40 and 50%. On CIFAR the result does not transfer. At 50% asymmetric noise smoothing beats the three main references in 13/14 on ImageNet50 and 0/14 on both CIFAR BYOL and SimCLR. Every budget out to 2,000 is in the chart.

## Matched MLP check

The same memberships were evaluated using both classifiers. Across 30 paired checkpoints at 20% and 50% symmetric noise, smoothed votes won 29/30 (+4.19 pp) with cosine 1NN and 1/30 (−3.11 pp) with the MLP. Disagreement won 28/30 (+3.86) with 1NN and 3/30 (−2.98) with MLP. The reference here is the maximum of MaxHerding, full-pool U-Herding and the matched ProbCover, evaluated separately at each budget with the same classifier. No original NPC result enters this check.

The separate human condition gave 12/12 (+1.82) for smoothing with 1NN and 0/12 (−2.12) with MLP. Disagreement won 12/12 (+1.79) with 1NN and 2/12 (−2.02) with MLP. This check rules out a general claim of better labeled sets across readouts. The selector explicitly targets changes to the nearest labeled example, which the MLP does not directly use.

Run noise_cpu.py byol simclr moco barlow imagenet50 then noise_cpu.py report. The source orders for U-Herding on the two additional banks are under cifar100_covsplit_20261208 on Phoenix. Membership hashes are checked against the original archives and the 210 fits are in noise_mlp.csv.
