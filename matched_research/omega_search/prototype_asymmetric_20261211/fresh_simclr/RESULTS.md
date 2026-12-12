# Fresh full-pool CIFAR-100 SimCLR comparison

The local-covariance prototype beat the strongest of the three original acquisition classifiers at 12 of 16 asymmetric-noise checkpoints, averaging +1.55 accuracy points. Adding graph diffusion, raw 1NN and SimpleShot to the references reduced this to 5/16, −0.78. Global covariance was the stronger of the two prototype geometries on average for this feature bank.

These are strict wins and mean accuracy differences in percentage points. Each noisy row combines four rates, 20%, 30%, 40% and 50%, at 100, 400, 800 and 1,400 labels. The strongest control is chosen separately at each budget and rate. All three prototype readouts and graph diffusion use ordinary MaxHerding's identical observed labels. The U-Herding and fixed ProbCover MLPs learn on their own genuine acquisitions.

| Labels | Local vs strongest native Max/U/ProbCover MLP | Local vs those three plus SimpleShot, raw 1NN and diffusion | Local vs those six plus global prototype | Local vs global alone |
|---|---:|---:|---:|---:|
| Clean | 4/4, +2.54 | 3/4, +0.52 | 0/4, −1.03 | 1/4, −0.66 |
| Symmetric 20–50% | 14/16, +4.14 | 11/16, +0.39 | 2/16, −0.65 | 6/16, −0.20 |
| Asymmetric 20–50% | 12/16, +1.55 | 5/16, −0.78 | 0/16, −1.22 | 4/16, −0.37 |
| CIFAR-100N | 4/4, +4.19 | 3/4, +0.30 | 1/4, −0.53 | 2/4, −0.04 |

Against the six external controls, the global prototype won **12/16, +0.59** on symmetric noise, **7/16, −0.42** on asymmetric noise, **3/4, +1.19** on clean data and **3/4, +0.34** on fixed human labels. Within the asymmetric rates, local's mean gap against those six was **−0.01, −0.04, −0.83 and −2.25** at 20%, 30%, 40% and 50%.

Across all fourteen budgets from 100 to 1,400, local beat global on **12/56 asymmetric comparisons**, averaging **−0.45 pp** (paired 95% test-image interval **−0.62 to −0.29**). On symmetric noise it won **16/56, −0.37 pp** (**−0.53 to −0.21**). The clean gap was **−0.80 pp** (**−1.01 to −0.58**). Human labels gave **−0.18 pp** (**−0.39 to +0.03**). These intervals keep each test image's predictions together across all nested budgets and noise rates. [Image-level intervals](test_intervals.csv)

All 140 diffusion checkpoints finished. Against diffusion alone, the local prototype won **44/56, +0.38** under symmetric noise and **21/56, −0.34** under asymmetric noise. Against the strongest of diffusion, global prototypes, SimpleShot and raw 1NN on the identical labels, the results were **8/56, −0.65** and **1/56, −0.90**, respectively.

The 45,000 eligible training images and official clean test set match the original split. The portable bank was reconstructed from the same SimCLR checkpoint on different hardware. The synthetic annotations come from independent draw 2026121203; clean and human labels retain their original values. The study uses the same previously recorded 300-epoch native CPU reference classifiers for this exact bank and draw. All 120 native reference membership hashes match their original acquired image and observed-label orders. The initial diffusion solution passed an independent float64 SciPy conjugate-gradient check, with maximum absolute difference $5.22\times10^{-8}$.

[Paired checkpoints](paired.csv) · [Per-rate summaries](summary.csv) · [Global prototype control](global_control.csv) · [Frozen protocol](PROTOCOL.md)
