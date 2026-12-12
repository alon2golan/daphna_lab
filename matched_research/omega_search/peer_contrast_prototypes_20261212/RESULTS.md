# Peer-supported class prototypes

All acquisitions are unmodified MaxHerding. The primary head uses local covariance. Counts give strict wins / paired checkpoints and mean accuracy gain in percentage points. The four budgets are 100, 400, 800 and 1,400. Both versions of Liang and the global-head ablation are in the paired file.

| Dataset and features | Labels | Original prototype | Peer agreement alone | Liang cosine | Registered external panel |
|---|---|---:|---:|---:|---:|
| CIFAR-100 BYOL | Asymmetric 20–50% | 6/16, -0.47 | 6/16, +0.01 | 13/16, +0.37 | 2/16, -1.43 |
| CIFAR-100 BYOL | CIFAR-100N human | 2/4, +0.14 | 1/4, +0.01 | 3/4, +0.14 | 2/4, -0.35 |
| CIFAR-100 BYOL | Clean | 0/4, -0.57 | 3/4, +0.02 | 4/4, +0.48 | 0/4, -1.10 |
| CIFAR-100 BYOL | Symmetric 20–50% | 8/16, +0.18 | 7/16, +0.01 | 10/16, +0.11 | 4/16, -0.56 |
| CIFAR-100 SimCLR, fresh draw | Asymmetric 20–50% | 6/16, +0.05 | 10/16, +0.02 | 10/16, +0.11 | 1/16, -1.34 |
| CIFAR-100 SimCLR, fresh draw | CIFAR-100N human | 3/4, +0.21 | 3/4, +0.03 | 3/4, +0.10 | 0/4, -0.72 |
| CIFAR-100 SimCLR, fresh draw | Clean | 1/4, -0.23 | 3/4, +0.03 | 3/4, +0.34 | 0/4, -1.28 |
| CIFAR-100 SimCLR, fresh draw | Symmetric 20–50% | 14/16, +0.65 | 6/16, +0.01 | 12/16, +0.18 | 0/16, -0.91 |
| ImageNet50 BYOL | Asymmetric 20–50% | 10/16, -0.15 | 9/16, +0.02 | 7/16, +0.23 | 3/16, -1.58 |
| ImageNet50 BYOL | Clean | 0/4, -0.50 | 4/4, +0.06 | 4/4, +0.41 | 0/4, -1.73 |
| ImageNet50 BYOL | Symmetric 20–50% | 11/16, +0.42 | 12/16, +0.04 | 7/16, -0.05 | 5/16, -0.64 |
| CIFAR-100 SimCLR | Asymmetric 20–50% | 9/16, +0.06 | 10/16, +0.02 | 12/16, +0.14 | 0/16, -1.72 |
| CIFAR-100 SimCLR | CIFAR-100N human | 3/4, +0.21 | 3/4, +0.03 | 3/4, +0.10 | 0/4, -0.85 |
| CIFAR-100 SimCLR | Clean | 1/4, -0.23 | 3/4, +0.03 | 3/4, +0.34 | 0/4, -1.28 |
| CIFAR-100 SimCLR | Symmetric 20–50% | 13/16, +0.82 | 11/16, +0.04 | 9/16, +0.05 | 5/16, -0.51 |
| STL-10 SimCLR, draw 21 | Asymmetric 20–50% | 12/16, +0.91 | 3/16, -0.15 | 7/16, -0.18 | 9/16, -0.79 |
| STL-10 SimCLR, draw 21 | Clean | 0/4, -0.51 | 1/4, -0.10 | 2/4, -0.02 | 0/4, -2.90 |
| STL-10 SimCLR, draw 21 | Symmetric 20–50% | 5/16, +0.06 | 5/16, -0.08 | 4/16, -0.15 | 4/16, -0.66 |
| STL-10 SimCLR, draw 22 | Asymmetric 20–50% | 11/16, +0.64 | 1/16, -0.40 | 1/16, -0.39 | 9/16, +0.32 |
| STL-10 SimCLR, draw 22 | Symmetric 20–50% | 4/16, -0.41 | 1/16, -0.23 | 1/16, -0.43 | 3/16, -0.97 |

For CIFAR and ImageNet the registered panel contains native methods, frozen graph classifiers and Correct & Smooth. For STL the registered panel comes from its separate source-mass study. They are compared separately.

[Method and controls](PROTOCOL.md) · [Every measured pair](paired.csv)
