# Separate solo-learn BYOL ProbCover validation

Both ordinary query weights use the same certified 45,000-image BYOL reconstruction and original ProbCover. The raw parent, MaxHerding and full-pool classifier U-Herding have their own numeric readout on this bank. Each reference result enters only after its exact noise vector and budget match. [Design](../RECOVERED_BYOL.md)

This additional reconstruction has 189/216 planned candidate and independent-row scores. It is separate from the 78 original decisions. Dashes indicate unavailable pairs.

| Condition | Evaluator | vs ProbCover | vs independent rows | vs strongest three |
|---|---|---:|---:|---:|
| clean | mlp | 0/4, -2.15 | 0/4, -0.64 | 0/4, -2.15 |
| clean | one_nn | 0/14, -3.01 | 2/14, -0.72 | 0/14, -3.01 |
| symmetric | mlp | 1/15, -1.44 (15/16 available) | 1/15, -0.99 (15/16 available) | 1/13, -1.39 (13/16 available) |
| symmetric | one_nn | 11/56, -0.91 | 12/56, -0.52 | 11/52, -0.81 (52/56 available) |
| cifar100n | mlp | — | — | — |
| cifar100n | one_nn | — | — | — |
