# How much unlabeled mass should PT-MAP trust?

The released update gives the unlabeled center 98.6% of the weight on average across the measured class means. Giving it 50% improved accuracy in 146/146 paired comparisons. The reliability rule averaged 76.2% and lost to the fixed half in all 100 CIFAR comparisons. Each transport arm scored 0/146 strict wins against the strongest external control.

Four classifiers use the same images, observed labels, training-pool transport and independent test queries. The only change is the fraction assigned to the unlabeled class mean. Fixed half means equal total hard and soft class mass. [Study design and formulas](PROTOCOL.md) · [20-epoch check against the official release](reference_cpu.json)

Each entry gives strict wins / paired budgets and mean accuracy difference in percentage points. Clean includes 100 through 1,400 labels. Symmetric and asymmetric each include four noise rates at 100, 400, 800 and 1,400 labels. The human condition has those four budgets.

| Bank | Condition | Reliability vs PT-MAP | Reliability vs best fixed fraction | Equal mass vs PT-MAP | Equal mass vs strongest external | Reliability vs strongest external |
|---|---|---:|---:|---:|---:|---:|
| simclr | clean_14 | 14/14, +6.75 | 0/14, -1.16 | 14/14, +7.90 | 0/14, -4.27 | 0/14, -5.42 |
| simclr | symmetric | 15/16, +3.75 | 0/16, -4.54 | 16/16, +8.29 | 0/16, -6.03 | 0/16, -10.57 |
| simclr | asymmetric | 16/16, +4.23 | 0/16, -1.52 | 16/16, +5.75 | 0/16, -4.00 | 0/16, -5.52 |
| simclr | cifar100n | 4/4, +4.39 | 0/4, -2.38 | 4/4, +6.78 | 0/4, -3.89 | 0/4, -6.27 |
| byol | clean_14 | 14/14, +9.38 | 0/14, -1.60 | 14/14, +10.98 | 0/14, -3.06 | 0/14, -4.66 |
| byol | symmetric | 16/16, +7.12 | 0/16, -5.70 | 16/16, +12.82 | 0/16, -5.55 | 0/16, -11.25 |
| byol | asymmetric | 16/16, +7.20 | 0/16, -2.20 | 16/16, +9.41 | 0/16, -3.63 | 0/16, -5.83 |
| byol | cifar100n | 4/4, +7.58 | 0/4, -2.49 | 4/4, +10.08 | 0/4, -3.60 | 0/4, -6.09 |
| imagenet50 | clean_14 | 14/14, +19.36 | 8/14, -0.42 | 14/14, +19.77 | 0/14, -6.00 | 0/14, -6.41 |
| imagenet50 | symmetric | 16/16, +18.34 | 1/16, -6.18 | 16/16, +24.52 | 0/16, -8.47 | 0/16, -14.65 |
| imagenet50 | asymmetric | 16/16, +15.91 | 5/16, -1.84 | 16/16, +17.75 | 0/16, -5.72 | 0/16, -7.56 |

External comparisons use the maximum available each budget. They include raw MaxHerding, classifier U-Herding, ProbCover, available published acquisition controls, same-label supervised and graph-diffusion classifiers, and both published and matched Correct & Smooth configurations at all four primary budgets. Ten additional clean budgets omit Correct & Smooth. Methods represented per cell and winning references are saved in the paired file.

| Bank | Training rows | Test rows | Train minimum | Preprocessing | Completed cells |
|---|---:|---:|---:|---|---:|
| simclr | 45,000 | 10,000 | 0 | sqrt, normalize, separate train means, normalize | 50/50 |
| byol | 45,000 | 10,000 | 0 | sqrt, normalize, separate train means, normalize | 50/50 |
| imagenet50 | 57,847 | 2,500 | 0 | sqrt, normalize, separate train means, normalize | 46/46 |

[All paired results](paired.csv) · [Per-rate summaries](summary.csv) · [Absolute accuracy and transport diagnostics](accuracy.csv)

[Paired 95% test-image intervals](intervals.csv) condition on the fitted models and annotation vectors. Test images, stratified by class, are resampled jointly across all budget predictions.
