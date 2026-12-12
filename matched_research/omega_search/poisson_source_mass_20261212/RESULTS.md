# Poisson source mass on fixed active labels

The cross-dataset criterion failed. On ImageNet50 with 20–50% symmetric noise, raw source mass beat the original Poisson classifier at 3/56 matched budgets and rates, averaging -0.91 percentage points.

Only the strength of each observed label changes. Every image is assigned to its nearest labeled image, including itself when labeled. A label representing twice the average number of training images injects twice the source of the original Poisson method. The graph, mixing time, class balancing and held-out prediction rule are identical in all arms. [Prospective protocol and formulas](PROTOCOL.md) · [Related methods](RELATED.md).

Entries show strict paired wins, number of available checkpoints and mean gain in percentage points. The four primary budgets are 100, 400, 800 and 1,400. The classifier panel includes the unit-source parent, global/local prototypes, published graph diffusion and four published/matched Correct & Smooth heads. The full panel also requires native MaxHerding, U-Herding and ProbCover MLPs.

| Feature bank and regime | Raw mass vs unit | Half-shrunk vs unit | Raw vs strongest classifier | Raw vs full panel |
|---|---:|---:|---:|---:|
| fresh, clean | 0/4, -0.67 | 0/4, -0.29 | 0/4, -1.17 | 0/4, -1.17 |
| fresh, symmetric | 0/16, -0.92 | 2/16, -0.39 | 0/16, -3.82 | 0/16, -3.82 |
| fresh, asymmetric | 1/16, -0.56 | 3/16, -0.19 | 1/16, -1.27 | 0/16, -1.32 |
| fresh, cifar100n | 0/4, -0.65 | 1/4, -0.20 | 0/4, -1.90 | 0/4, -1.90 |
| simclr, clean | 0/4, -0.67 | 0/4, -0.29 | 0/4, -1.17 | 0/4, -1.17 |
| simclr, symmetric | 0/16, -1.03 | 2/16, -0.38 | 0/16, -4.17 | 0/16, -4.17 |
| simclr, asymmetric | 3/16, -0.48 | 7/16, -0.07 | 3/16, -1.09 | 3/16, -1.09 |
| simclr, cifar100n | 0/4, -0.65 | 1/4, -0.20 | 0/4, -1.90 | 0/4, -1.90 |
| imagenet50, clean | 0/4, -0.60 | 0/4, -0.26 | 0/4, -0.60 | 0/4, -0.93 |
| imagenet50, symmetric | 0/16, -1.13 | 2/16, -0.37 | 0/16, -3.21 | 0/16, -3.21 |
| imagenet50, asymmetric | 2/16, -0.88 | 5/16, -0.35 | 0/16, -2.63 | 0/16, -2.63 |
| stl21, clean | 0/4, -1.21 | 0/4, -0.54 | 0/4, -3.02 | 0/4, -4.25 |
| stl21, symmetric | 2/16, -1.38 | 3/16, -0.48 | 0/16, -4.14 | 0/16, -4.14 |
| stl21, asymmetric | 7/16, -0.74 | 9/16, +0.03 | 3/16, -2.53 | 3/16, -2.59 |
| stl22, symmetric | 1/16, -1.53 | 3/16, -0.44 | 0/16, -2.93 | 0/16, -2.93 |
| stl22, asymmetric | 2/16, -2.04 | 3/16, -0.91 | 0/16, -6.90 | 0/16, -6.90 |

The primary sets use identical MaxHerding memberships across all graph and prototype heads. U-Herding and ProbCover MLPs have their own acquisitions and use matched annotation vectors, budgets and test images. Source-bank Correct & Smooth and all three historical native MLPs share four matched budgets. The independent SimCLR dataset has broader non-native control coverage. ProbCover is a separate within-order sensitivity experiment.

## All 14 budgets against the actual unit-source parent

| Bank and selection | Clean | Symmetric 20–50% | Asymmetric 20–50% | Fixed human CIFAR-100N |
|---|---:|---:|---:|---:|
| fresh, maxherding | 0/14, -0.53 | 1/56, -0.78 | 5/56, -0.46 | 0/14, -0.71 |
| fresh, probcover | 0/14, -0.71 | 4/56, -0.79 | 1/56, -1.28 | 1/14, -0.72 |
| imagenet50, maxherding | 0/14, -0.55 | 3/56, -0.91 | 5/56, -0.91 | — |
| simclr, maxherding | 0/14, -0.53 | 0/56, -1.01 | 14/56, -0.38 | 0/14, -0.71 |
| stl21, maxherding | 1/14, -1.18 | 8/56, -1.71 | 17/56, -1.57 | — |
| stl22, maxherding | — | 5/56, -1.05 | 6/56, -1.98 | — |

## Released mixing rule and graph coverage

The July 2020 authors’ code starts its stopping-time walk with probabilities proportional to one minus each labeled image’s observed class frequency. The prototype source and shrinkage control use exactly that same stopping time. The initial attempt following the paper’s uniform-walk description is excluded. The degree-weighted mean and official CPU prediction replay are recorded per bank.

| Bank and order | Connected component sizes | Released times calculated | Unavailable cases | Largest difference vs authors at validation |
|---|---|---:|---:|---:|
| byol, maxherding | 44920, 37, 31, 12 | 0 | 140 | no validated evaluation yet |
| fresh, maxherding | 45000 | 140 | 0 | 0 / 10000 labels |
| fresh, probcover | 45000 | 140 | 0 | 0 / 10000 labels |
| imagenet50, maxherding | 57847 | 126 | 0 | 0 / 2500 labels |
| simclr, maxherding | 45000 | 140 | 0 | 0 / 10000 labels |
| stl21, maxherding | 5000 | 126 | 0 | 0 / 8000 labels |
| stl22, maxherding | 5000 | 112 | 0 | 0 / 8000 labels |

In a disconnected graph, any unseeded component keeps zero probability at every iteration. If that component contains a node with global stationary probability above the published tolerance, the released stopping condition can never hold. The tables omit any such case and leave its graph intact. The BYOL diagnostic records separately 40 cases impossible for any number of iterations, 90 excluded analytically through 20,000 iterations, and 10 still failing at 20,000 actual iterations.

[Full 14-budget pairs](paired.csv) · [Per-rate tables](summary.csv) · [Published Poisson itself vs earlier references](published_parent.csv) · [Advancement decisions](decision.json) · [Separating within-class and between-class mass](class_balance/RESULTS.md).
