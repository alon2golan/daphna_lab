# Can local neighbor information select better labels?

The [signal weight](PROTOCOL.md) changes the target vote in MaxHerding. All labels and test predictions use the original feature space. This isolates the effect of choosing images. The three main controls are MaxHerding, classifier U-Herding and historical ProbCover. Take the best accuracy of those three separately at each budget.

| Classifier and labels | vs MaxHerding | vs strongest of three |
|---|---:|---:|
| 1NN, clean | 38/42, +0.73 | 12/42, −1.36 |
| MLP, clean | 8/12, +0.40 | 3/12, −1.14 |
| MLP, symmetric 20–50% | 26/48, −0.21 | 11/48, −1.79 |
| MLP, asymmetric 20–50% | 31/48, +0.20 | 15/48, −1.22 |
| MLP, CIFAR-100N | 5/8, +0.64 | 2/8, −0.64 |

Entries give strict wins and mean accuracy change in percentage points. 1NN uses 100–1,400 labels in steps of 100. The original MLP uses 100, 400, 800 and 1,400. The same three feature banks contribute to each synthetic and clean row. The two CIFAR-100 banks contribute to the separate human row. All 116 MLP checks finished. None of the 29 bank and annotation combinations passed the [screen](gate.csv). The large classifier gains did not transfer to this selection weight.

[Matched pairs](paired.csv) · [Feature-specific summaries](summary.csv) · [Selection overlap](overlap.csv)
