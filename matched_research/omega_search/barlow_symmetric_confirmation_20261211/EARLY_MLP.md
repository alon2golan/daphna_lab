# Native MLP confirmation on fresh Barlow symmetric-noise draws

Four pilot budgets are 100, 400, 800 and 1,400 labels. A joint win requires both candidates to beat every reference at the same budget. The preregistered gate requires at least three wins and a mean joint gain of +0.50 points in each heavy rate on each draw.

| Draw | Noise | Joint wins | Mean joint gain (pp) | Four-reference coverage |
|---:|---:|---:|---:|---|
| 1 | 20% | 2/4 | -1.62 | 4/4 budgets |
| 1 | 30% | 0/4 | -1.54 | 4/4 budgets |
| 1 | 40% | 0/4 | -3.94 | 4/4 budgets |
| 1 | 50% | 1/4 | -2.71 | 4/4 budgets |
| 2 | 20% | 1/4 | -1.03 | 4/4 budgets |
| 2 | 30% | 1/4 | -0.22 | 4/4 budgets |
| 2 | 40% | 3/4 | +0.55 | 4/4 budgets |
| 2 | 50% | 2/4 | -0.46 | 4/4 budgets |

The family failed the heavy-noise confirmation gate. Both individual candidates also failed on draw 1 at both primary rates. All 32 fresh-draw budget comparisons include all four references. See early_mlp.csv for the individual accuracies at each checkpoint.

The following comparison holds the budgets and the three original references fixed across draws. Every cell contains four complete paired native MLP results. The only experimental input that changes across columns is the synthetic annotation vector. Each method that uses labels reacquires images on the new draw.

| Symmetric noise | Discovery draw 0 | Fresh draw 1 | Fresh draw 2 |
|---|---:|---:|---:|
| 20% | 2/4, −0.16 pp | 2/4, −0.86 pp | 2/4, −0.70 pp |
| 30% | 1/4, +0.04 pp | 1/4, −1.27 pp | 1/4, −0.22 pp |
| 40% | 3/4, +1.63 pp | 0/4, −3.74 pp | 3/4, +0.77 pp |
| 50% | 3/4, +0.90 pp | 1/4, −2.71 pp | 3/4, +0.22 pp |
