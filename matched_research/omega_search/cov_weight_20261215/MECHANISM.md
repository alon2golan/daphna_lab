# Why do closer-only disagreement votes help cosine 1NN?

A mislabeled image can be near thousands of test images or none. Giving the area a new labeled image can move it closer than the earlier incorrect representative. This can reduce the number of predictions using the incorrect label without detecting, correcting or discarding any annotation.

## Post-selection identity

For each test example let i be the 1NN representative among the **actual selected images**. Let y be the test class, c the representative's true class and a its observed annotation. Define a match as c=y, harm as c=y but a≠y, and rescue as c≠y but a=y. Exactly

$$\Pr(a=y)=\Pr(c=y)-\Pr(c=y, a\ne y)+\Pr(c\ne y, a=y).$$

Exposure is the separate event a≠c. It includes cases where both c and a are incorrect. All images are weighted equally in evaluation. These counts require true classes and are used only for retrospective analysis. No selection, classification, relabeling or filtering uses them. The archived acquisition order and labels are verified against the original membership digests first. All 7,320 original measurements were reproduced. Run mechanism.py for byol, simclr and imagenet50, then mechanism.py report. See mechanism.csv and the three per-bank files.

## Observed means

These are percentage values averaged over the 14 nested budgets from 100 to 1,400, the three feature banks, four symmetric noise levels at 20–50% and five fixed draws per level. Equal weight per budget and condition. Banks and budgets are correlated. The two methods use the same hidden full-pool annotations. The ImageNet50 radius was previously selected using the clean test set.

| Acquisition | Wrong labels | Exposure | Match | Harm | Rescue | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| ProbCover | 35.22 | 35.55 | 58.52 | 20.78 | 0.20 | 37.94 |
| Closer only · disagreement | 35.53 | 27.82 | 57.03 | 14.21 | 0.19 | 43.00 |

The gain over ProbCover alone is +5.06 pp. Fewer source matches cost 1.49 pp. Fewer matches spoiled by noise added 6.57 pp. Rescue changed little. Small discrepancies come from rounding. The fixed stronger-of-two comparison with MaxHerding gives +4.31 pp, a different reference.

At 50% asymmetric noise exposure dropped only 0.59 pp while the match rate dropped 1.18 pp. The net result against ProbCover was −0.23 pp. A local reassignment matters directly for a nearest-neighbor classifier. These statistics do not predict what a trained neural classifier will do. Repeating the same original test split with new annotation vectors measures robustness to draws, not to new images.
