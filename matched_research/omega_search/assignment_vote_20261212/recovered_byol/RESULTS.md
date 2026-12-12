# Separate solo-learn BYOL ProbCover validation

Both ordinary query weights use the same certified 45,000-image BYOL reconstruction and original ProbCover. The raw parent, MaxHerding and full-pool classifier U-Herding have their own numeric readout on this bank. Each reference result enters only after its exact noise vector and budget match. [Design](../RECOVERED_BYOL.md)

| Condition | Evaluator | vs ProbCover | vs independent rows | vs strongest three |
|---|---|---:|---:|---:|
| clean | mlp | 0/4, -2.15 | 0/4, -0.64 | 0/4, -2.15 |
| clean | one_nn | 0/14, -3.01 | 2/14, -0.72 | 0/14, -3.01 |
| symmetric | mlp | 1/13, -1.36 | 1/13, -0.91 | 1/11, -1.28 |
| symmetric | one_nn | 11/46, -0.92 | 12/46, -0.51 | 11/42, -0.79 |
| cifar100n | mlp | — | — | — |
| cifar100n | one_nn | — | — | — |
