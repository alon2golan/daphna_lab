# Does the new weight alone help the paper methods?

Effective dimension cleared the clean 1NN reference target with the shared kernel. Testing it on the original kernels measures how much of the result is due to changing only omega. Keep every implementation choice from [the previous kernel transfer](COVER_CHANCE.md) fixed. Use each original selector's own first 100, same eligible set, selection steps, kernel, budget and evaluator. Replay the unit controls for all 2,000 images. Add the same immediate squared overlap and its effective-dimension multiplier in the 19 subsequent batches. Use the first 100 for support and immediately include each next choice, including pending images. No uncertainty classifier or labels enter acquisition. Match all clean, fixed human, symmetric and asymmetric labels with full CIFAR alignment validation as elsewhere. Always evaluate the original clean test targets. Analyze cosine 1NN for all 100 through 2,000 using the same first 14 checkpoints for comparison. Require a positive average change and at least 12 wins vs the matched parent on each bank before considering the method a plug-in improvement. A gain on a shared kernel alone does not imply transfer.

## Results

The unit paths matched all 2,000 original selections for each kernel on each primary bank. Across 42 clean 1NN checkpoints, the change won 27 (+0.134 percentage points) relative to MaxHerding and 14 (−0.198) relative to ProbCover. Each comparison has three required first-batch ties.

| Fixed kernel | CIFAR-100 BYOL | CIFAR-100 SimCLR | ImageNet50 BYOL | vs. strongest family across all three |
|---|---:|---:|---:|---:|
| MaxHerding | 10/14 +0.136 | 10/14 +0.233 | 7/14 +0.034 | 1/42 −2.422 |
| ProbCover | 9/14 +0.185 | 3/14 −0.127 | 2/14 −0.651 | 12/42 −0.340 |

Against the matching unit control on symmetric 20–50%, MaxHerding won 107/168 (+0.387) and ProbCover 42/168 (−0.299). Asymmetric results were 97/168 (+0.197) and 27/168 (−0.593). The fixed human CIFAR-100N comparison gave 18/28 (+0.431) and 16/28 (+0.181). Neither direct transfer cleared the clean criterion.

Run `python mass_direct.py BANK` for byol, simclr and imagenet50 using the checked MaxHerding caches from the earlier transfer. Run `python mass_direct.py lock` and `python mass_direct.py test`. The scorecard is in **Support normalization → Direct transfers**.
