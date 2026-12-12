# Published classical DAEM acquisition

The authors’ pinned selector chooses its first active batch after a shared 500-image random start. The frozen-feature classifier and seed follow each lab bank. Accuracy uses clean test labels. Every comparison pairs the same bank, noise vector, seed, budget and evaluator. Rows at 100–500 are random initialization and are excluded from the following table.

| Bank | Regime | Native comparator | Wins / measured | Planned | Mean gain (pp) |
|---|---|---|---:|---:|---:|
| fresh_simclr | clean | best_core | 1/2 | 2 | -0.92 |
| fresh_simclr | clean | random500_control | 9/9 | 9 | +3.63 |
| fresh_simclr | clean | random500_maxherding | 1/2 | 2 | +0.33 |
| fresh_simclr | symmetric | best_core | 0/8 | 8 | -2.93 |
| fresh_simclr | symmetric | random500_control | 36/36 | 36 | +2.83 |
| fresh_simclr | symmetric | random500_maxherding | 3/8 | 8 | -0.99 |
| fresh_simclr | asymmetric | best_core | 0/8 | 8 | -3.51 |
| fresh_simclr | asymmetric | random500_control | 32/36 | 36 | +1.84 |
| fresh_simclr | asymmetric | random500_maxherding | 1/8 | 8 | -0.97 |
| fresh_simclr | human | best_core | 0/2 | 2 | -3.34 |
| fresh_simclr | human | random500_control | 9/9 | 9 | +2.13 |
| fresh_simclr | human | random500_maxherding | 1/2 | 2 | -0.10 |

Fresh SimCLR has existing native MaxHerding, full-pool classifier U-Herding and ProbCover checkpoints at 800 and 1,400 after the warm start. The supplementary random500_maxherding arm starts on DAEM’s exact initial 500 labeled images and then follows ordinary Gaussian MaxHerding. DAEM versus random continuation and raw 1NN cover every hundred from 600 to 1,400. The two original banks compare against eight archival controls, including released U-Herding, TypiClust and both NPC variants.

## Applying the same prototype classifier

At each original budget from 600 through 1,400, the first comparison gives both selectors the same local-covariance prototype classifier. The second gives two prototype classifiers DAEM’s identical labels. Cells show strict wins / measured budgets and mean percentage-point difference.

| Dataset and features | Noise | MaxHerding local minus DAEM local | DAEM local minus DAEM global |
|---|---|---:|---:|
| simclr | clean | 9/9, +1.98 | 2/9, -0.19 |
| simclr | symmetric | 36/36, +2.91 | 21/36, +0.21 |
| simclr | asymmetric | 32/36, +2.21 | 14/36, -0.11 |
| simclr | human | 9/9, +2.97 | 9/9, +0.36 |
| imagenet50 | clean | 3/9, -0.30 | 9/9, +1.74 |
| imagenet50 | symmetric | 20/36, +0.97 | 36/36, +4.76 |
| imagenet50 | asymmetric | 20/36, +3.53 | 31/36, +3.61 |

[Formula and training protocol](PROTOCOL.md) · [All paired test accuracies](paired.csv) · [Both evaluators](regimes.csv) · [Our acquisitions versus DAEM](research_vs_daem_regimes.csv) · [GOAT-AL source audit](GOAT_AL.md)
