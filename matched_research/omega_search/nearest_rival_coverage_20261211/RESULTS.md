# Nearest-rival coverage improves CIFAR BYOL MaxHerding but misses the cross-bank threshold

Initialize each target’s coverage with its similarity to the nearest image in another feature cluster. Ordinary MaxHerding initializes that value to zero. Both then buy the image with the largest total improvement, $\sum_j [K_{ij}-a_j]_+$. The method uses unlabeled training features to compute this initial value once. Setting it back to zero reproduced every one of the first 100 ordinary MaxHerding purchases on all three banks. [Frozen formula, evaluator and thresholds](PROTOCOL.md)

All 238 candidate cosine 1NN scores and 20 candidate 300-epoch MLP fits finished. No bank passed the predeclared 1NN screen, so the protocol stopped after the clean and fixed-human MLP fits. The strongest control is the highest accuracy at each budget among MaxHerding, classifier U-Herding and the fixed and calibrated versions of ProbCover. Cells below give mean percentage-point differences and strict budget wins.

| Bank and annotations | 1NN vs MaxHerding | 1NN vs strongest | MLP vs MaxHerding | MLP vs strongest |
|---|---:|---:|---:|---:|
| CIFAR-100 BYOL, clean | +2.95 (14/14) | −2.08 (1/14) | +1.57 (4/4) | −1.34 (1/4) |
| CIFAR-100 BYOL, human | +3.71 (14/14) | −0.89 (1/14) | +1.96 (3/4) | +0.27 (2/4) |
| CIFAR-100 SimCLR, clean | +0.59 (11/14) | −0.65 (2/14) | +0.20 (1/4) | −0.59 (1/4) |
| CIFAR-100 SimCLR, human | +0.77 (11/14) | +0.15 (6/14) | +0.73 (3/4) | −0.14 (1/4) |
| ImageNet50 BYOL, clean | −1.37 (1/14) | −1.37 (1/14) | −4.65 (0/4) | −5.57 (0/4) |

| 1NN vs strongest at each synthetic noise level | Symmetric 20% | Symmetric 30% | Symmetric 40% | Symmetric 50% |
|---|---:|---:|---:|---:|
| CIFAR-100 BYOL | −4.45 (1/14) | −4.20 (1/14) | −4.99 (1/14) | −4.69 (1/14) |
| CIFAR-100 SimCLR | −0.49 (3/14) | −0.50 (3/14) | −0.61 (4/14) | −1.09 (2/14) |
| ImageNet50 BYOL | −3.09 (0/14) | −2.64 (0/14) | −0.64 (4/14) | −0.81 (2/14) |

**Comparison with Netta’s NPC.** On clean CIFAR BYOL the candidate’s native MLP beat the original AUM-filtered NPC linear classifier by +2.38 pp (4/4). Giving both acquisitions the same all-purchase MLP reversed that comparison to −1.03 (1/4). On SimCLR those differences were +2.16 (4/4) and −0.28 (1/4). On ImageNet50 they were +9.29 (4/4) and +5.57 (4/4), where ordinary MaxHerding still beat the candidate. These two comparisons isolate different changes. All 40 original NPC and Weighted NPC checkpoints have verified fit-input hashes and purchase labels. [CIFAR BYOL](byol/original_npc_paired.csv) · [CIFAR SimCLR](simclr/original_npc_paired.csv) · [ImageNet50](imagenet50/original_npc_paired.csv)

On clean ImageNet50 the candidate beat the released TypiClust by +0.62 (10/14) and released U-Herding by +1.39 (9/14) in cosine 1NN. Comparing against the best of all available papers at each budget gave −1.52 (1/14). These outcomes share the fixed pool, acquisition seed and evaluation set within each bank. [Matched ImageNet50 published controls](imagenet50/paper_clean_paired.csv)

Complete budget-by-budget results include the winning reference, absolute accuracies and paired differences. [BYOL 1NN](byol/one_nn_paired.csv) · [BYOL MLP](byol/mlp_paired.csv) · [SimCLR 1NN](simclr/one_nn_paired.csv) · [SimCLR MLP](simclr/mlp_paired.csv) · [ImageNet50 1NN](imagenet50/one_nn_paired.csv) · [ImageNet50 MLP](imagenet50/mlp_paired.csv) · [Verified scheduler IDs](jobs.csv)
