# Degree-preserving ProbCover

None of the 17 bank/condition combinations passed the registered 1NN rule. Every raw 0.65 ProbCover order matched all 1,400 archived purchases. The intervention preserved the exact indegree of all 45,000 targets on each CIFAR bank and 57,847 ImageNet50 targets. It changed 6.59%, 8.67% and 8.69% of the coverage partners on BYOL, SimCLR and ImageNet50, respectively.

Each cell shows the candidate's mean accuracy gain in percentage points and strict wins across 14 budgets against the best per-budget accuracy among raw fixed ProbCover, calibrated ProbCover, MaxHerding, classifier-margin U-Herding, NPC, and weighted NPC. All arms use the same raw cosine 1NN readout.

| Condition | CIFAR-100 BYOL | CIFAR-100 SimCLR | ImageNet50 BYOL |
|---|---:|---:|---:|
| Clean | −0.72 (1/14) | +0.10 (9/14, one tie) | −5.14 (0/14) |
| Symmetric 20% | −2.27 (0/14) | −0.83 (2/14) | −5.56 (0/14) |
| Symmetric 30% | −2.44 (2/14) | −0.86 (3/14) | −5.40 (0/14) |
| Symmetric 40% | −3.03 (3/14) | −0.15 (7/14) | −3.60 (1/14) |
| Symmetric 50% | −3.03 (3/14) | −1.18 (2/14) | −3.21 (1/14) |
| CIFAR-100N human | −2.17 (3/14) | −0.60 (4/14) | — |

The strongest secondary result was CIFAR-100 SimCLR with 40% symmetric noise. It gained 0.71 pp against its direct raw 0.65 ProbCover baseline at all 14 budgets. It also gained 0.501 pp against the best of the four herding/coverage references, winning 13/14. Including the two NPC selections reduced the best-reference gap to −0.15 pp (7/14). This uses one original noise draw. On clean ImageNet50 the candidate gained 0.79 pp against raw ProbCover (11/14), while MaxHerding averaged 5.14 pp higher than the candidate and won all budgets. The registered six-reference gate qualified no cells for native MLP training.

`paired.csv` contains 1,904 matched contrasts across 238 candidate cells. `summary.csv` includes the four- and six-reference results plus each named control. Each bank directory contains the aggregate readouts, its geometry certificate and its promotion decision. `jobs.csv` records the six Slurm submissions. All training and test image-level data stayed on the cluster.
