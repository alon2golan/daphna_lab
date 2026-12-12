# Independent SimCLR draw

Four genuine trajectories per condition reached 1,400. Each parent with unit weights reproduced its complete 1,400-image order. Every acquired image and its observed label were checked against the shared eligible rows and full noise-vector digest. The native classifier used four budgets and cosine 1NN used all 14.

| Class-aligned target weight | Clean vs best three | Symmetric 20–50% | Asymmetric 20–50% | Official human annotations |
|---|---:|---:|---:|---:|
| Inside ProbCover | 1/4, −0.19 | 1/16, −0.68 | 1/16, −0.84 | 1/4, −0.49 |
| Inside MaxHerding | 1/4, −0.98 | 0/16, −1.41 | 0/16, −2.51 | 1/4, −1.23 |

Each entry is strict wins and mean difference in native-classifier percentage points against the highest of MaxHerding, classifier U-Herding and ProbCover per budget. The new acquisition missed its advancement threshold on the independent annotations. [Formula and protocol](../PROTOCOL.md) · [All paired results and ablations](paired.csv)
