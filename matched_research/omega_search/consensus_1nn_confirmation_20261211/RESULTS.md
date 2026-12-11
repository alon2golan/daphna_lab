# The ImageNet50 clean 1NN advantage did not transfer to CIFAR-100 BYOL

The consensus-target order lost at **all 14 budgets** against the strongest of MaxHerding, classifier U-Herding and fixed or calibrated ProbCover. Mean clean test accuracy difference was **−5.29 pp** with a paired 95% interval of **[−5.87, −4.78]**. The predeclared transfer criterion required at least 12 wins and +0.50 pp. Adding released TypiClust and released adaptive U-Herding to the comparison left the result unchanged.

| Clean cosine 1NN comparison | Original 10,000 test images | Excluded 5,000 validation images |
|---|---:|---:|
| MaxHerding | −0.26 (3/14) | +0.34 (9/14) |
| Lab classifier U-Herding | +0.06 (9/14) | +0.28 (11/14) |
| Fixed-radius ProbCover | −5.29 (0/14) | −2.50 (0/14) |
| Eligible-calibrated ProbCover | −3.13 (1/14) | +0.30 (5/14) |
| Released TypiClust | +0.83 (13/14) | +1.41 (14/14) |
| Released adaptive U-Herding | −0.01 (6/14) | −0.36 (2/14) |
| Strongest of all six per budget | −5.29 (0/14) | −2.50 (0/14) |

The paired 95% validation interval for the strongest comparison was [−3.17, −1.84] pp. All six acquisition methods excluded these 5,000 rows from their purchase and candidate pools. The lab and released U-Herding calibration heads split the already purchased labels; the frozen BYOL representation is common to all arms. Both intervals resample held-out images within class while preserving pairing across arms and budgets.

Against the four primary references' per-budget maximum, the candidate also lost 0/14 in each symmetric condition, scoring −6.64, −6.05, −6.42 and −5.46 pp at 20%, 30%, 40% and 50%, respectively. Official fixed CIFAR-100N scored −4.28 pp with 0/14 wins. All scores use original raw-feature cosine 1NN. For 444 independently archived controls, ordered labeled memberships matched exactly and only three 1NN accuracies differed by one test image. The first 100 ordinary MaxHerding choices replayed exactly.

[Protocol](PROTOCOL.md) · [Absolute accuracies](accuracy.csv) · [Budget-level comparisons](paired.csv) · [Condition results](summary.csv) · [Paired intervals](intervals.csv) · [Verified selector](byol/audit.json)
