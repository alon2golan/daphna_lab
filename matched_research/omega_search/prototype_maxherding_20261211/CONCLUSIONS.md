# MaxHerding with a local-covariance class prototype

**The clearest repeatable result is classification with symmetric label noise.** The released MaxHerding image selections and every observed label stay the same. Only the classifier changes. The two new acquisition weights tested alongside it failed their advancement criteria.

### Method

1. Run ordinary MaxHerding from an empty labeled set in batches of 100. Keep every observed label.
2. Normalize image features. For each eligible training image, subtract the mean feature of its 13 nearest other training images. Estimate the covariance $C$ of these residuals. Estimate the training mean $m$ from the original unit features.
3. Transform each training or test feature to $v=\mathrm{unit}((z-m)C^{-1/4})$. Floor eigenvalues of $C$ at one millionth of their mean. A direction with 16 times the local variance gets half the scale.
4. Form a prototype by summing the transformed labeled examples of each observed class and normalizing the sum. Predict the class with largest cosine similarity. Only training images determine the geometry.

The closest ablation uses exactly those steps with global feature covariance in step 2. The native MaxHerding comparison uses the identical labels to train its MLP. The reference panel also measures original U-Herding, ProbCover, TypiClust, and, where supported, NPC/Weighted NPC with their original classifiers. Additional reference classifiers include SimpleShot and a frozen-feature adaptation of graph diffusion. The available panel is documented by dataset. [Pseudocode and published precedents](../../../vast_herding_dashboard_20261120/NPC_PAIRED_METHODS.md) · [Graph diffusion definition](../prototype_diffusion_control_20261211/PROTOCOL.md)

### Original 100–1,400 label curves

Each cell gives strict wins over the strongest measured external reference at that budget and mean accuracy difference in percentage points. CIFAR-100 and ImageNet50 use one original annotation draw. STL-10 uses two new draws. Budgets on one learning curve are correlated.

| Dataset and encoder | 20–40% symmetric | 50% symmetric |
|---|---:|---:|
| CIFAR-100 BYOL | 34/42, +1.46 pp | 7/14, -0.11 pp |
| CIFAR-100 SimCLR | 36/42, +0.88 pp | 3/14, -0.63 pp |
| ImageNet50 BYOL | 38/42, +1.15 pp | 13/14, +1.67 pp |
| STL-10 SimCLR | 84/84, +1.71 pp | 27/28, +1.94 pp |

At 20–40% noise, both CIFAR encoders won every original checkpoint from 500 to 1,400 labels (30/30 each). At 100–400, BYOL won 4/12 and SimCLR won 6/12. The original clean curves won 12/14 on CIFAR-100 BYOL and 11/14 on SimCLR. Clean ImageNet50 won 5/14 and clean STL-10 won 1/4. Tiny ImageNet BYOL did not clear the screening threshold. CIFAR-100N has its own rows in the paired results.

At 50% noise, SimpleShot or 1NN on ordinary NPC's retained labels was the strongest measured external reference at 10/14 original CIFAR BYOL budgets and 13/14 CIFAR SimCLR budgets. On ImageNet50, diffusion was the strongest at 13/14 budgets.

### Two fresh annotation draws

Every adaptive selector ran its own acquisition history with the new noisy observations. All three banks reuse their original features, test images and training seed. The four native checkpoints were 200, 400, 800 and 1,400. The first comparison includes the full native panel and three published same-label classifier controls. The second adds graph diffusion and available alternate 1NN/SimpleShot classifiers on NPC-retained labels. The third also requires the candidate to beat the matched global-covariance prototype.

| Dataset and encoder | Full native panel and same-label classifiers | Expanded external references | Also including global covariance |
|---|---:|---:|---:|
| CIFAR-100 BYOL | 32/32, +2.37 pp | 19/32, +0.47 pp | 19/32, +0.15 pp |
| CIFAR-100 SimCLR | 31/32, +1.33 pp | 19/32, +0.24 pp | 4/32, -0.74 pp |
| ImageNet50 BYOL | 31/32, +2.73 pp | 28/32, +1.29 pp | 28/32, +1.16 pp |
| All three | 94/96, +2.14 pp | 66/96, +0.67 pp | 51/96, +0.19 pp |

Across both fresh draws at 20–40%, the local covariance alone gained +1.62 pp over global covariance on CIFAR BYOL and +3.11 pp on ImageNet50 BYOL. Global covariance led local covariance by 0.38 pp on CIFAR SimCLR. On STL-10 local and global were essentially even at 20–40%; local gained +2.14 pp at 50%. These comparisons isolate the neighbor-based component. [Test-image intervals](confirmation/test_image_intervals.csv) · [STL-10 intervals](../prototype_stl10_20261211/bootstrap.csv)

### Which family members win together?

Giving each selector the same local prototype classifier lets us compare genuine acquisition histories. On the original 20–40% runs, both MaxHerding and full-pool classifier-margin U-Herding beat the strongest external reference in 34/42 CIFAR BYOL, 35/42 CIFAR SimCLR and 35/42 ImageNet50 cells. We chose this two-selector subgroup after seeing the six-selector comparison.

On the fresh draws, using the lower accuracy of both selectors at each checkpoint gave the following results against the expanded external references.

| Bank | 20–40% symmetric | 50% symmetric |
|---|---:|---:|
| CIFAR-100 BYOL | 14/24, +0.51 pp | 3/8, -0.18 pp |
| CIFAR-100 SimCLR | 16/24, +0.37 pp | 2/8, -0.70 pp |
| ImageNet50 BYOL | 19/24, +0.86 pp | 7/8, +1.61 pp |

The six-selector family as a whole failed. The expected class-mean update and distance-to-boundary acquisition weights also failed with the native classifier. The evidence supports a noisy-label classifier candidate, particularly on ImageNet50 BYOL. Field-wide SOTA and a new winning acquisition rule remain open. [Full original comparisons](../prototype_diffusion_control_20261211/paired.csv) · [Fresh per-budget and per-draw results](confirmation/paired.csv) · [Family results](../prototype_common_head_20261211/confirmation/paired.csv) · [Boundary-weight failures](../prototype_boundary_omega_20261211/RESULTS.md)
