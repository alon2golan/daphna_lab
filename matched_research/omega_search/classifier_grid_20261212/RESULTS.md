# Same labeled images, five classifiers

[Open the Streamlit comparison](http://127.0.0.1:18510/classifier-comparison) · [Read the novelty assessment](prior/NOVELTY.md) · [Exact data by budget](../../../vast_herding_dashboard_20261120/classifier_scores.csv) · [All matched contrasts](breakdown.csv)

These are downstream prediction results. Within each acquisition, the input labels and their order are identical for every classifier. The primary summary uses the training-purity radius for ordinary ProbCover, original NPC's own retained set, MaxHerding, and classifier U-Herding. NPC does not have an archived trajectory on the two supplementary datasets. Historical and test-tuned ProbCover settings are separate in the app.

Entries show strict wins out of paired measurements and the mean test accuracy difference in percentage points. At each budget, the strongest standard classifier is the highest of cosine 1NN, unweighted cosine 5NN and the original 300-epoch MLP for that exact label set. A comparison against this maximum requires all three results. The individual local versus global contrast needs just those two. An asterisk indicates incomplete pairs. Every budget from 100 through 1,400 has equal weight. Counts are descriptive. The budgets share observations and the same test set.


## Clean labels

| Dataset and encoder | Local vs global | Local vs MLP | Local vs strongest standard | Global vs strongest standard |
|---|---:|---:|---:|---:|
| CIFAR-100 BYOL | 39/56, +0.45 | 56/56, +4.53 | 56/56, +4.25 | 55/56, +3.80 |
| CIFAR-100 SimCLR | 7/56, -0.60 | 56/56, +2.70 | 56/56, +2.27 | 56/56, +2.87 |
| CIFAR-100 Barlow Twins | 27/56, +0.16 | 56/56, +5.04 | 56/56, +4.62 | 56/56, +4.46 |
| CIFAR-100 MoCo | 39/56, +0.33 | 56/56, +4.74 | 56/56, +4.24 | 56/56, +3.91 |
| ImageNet50 BYOL | 46/56, +2.13 | 52/56, +3.20 | 52/56, +3.04 | 48/56, +0.91 |
| STL-10 SimCLR | 4/42, -1.13 | 6/42, -1.68 | 6/42, -1.70 | 13/42, -0.57 |
| Tiny ImageNet BYOL | 5/42, -0.73 | 42/42, +2.28 | 42/42, +1.76 | 42/42, +2.49 |

## Symmetric noise 20–50%

| Dataset and encoder | Local vs global | Local vs MLP | Local vs strongest standard | Global vs strongest standard |
|---|---:|---:|---:|---:|
| CIFAR-100 BYOL | 208/224, +1.36 | 224/224, +8.01 | 224/224, +6.56 | 222/224, +5.20 |
| CIFAR-100 SimCLR | 87/224, -0.15 | 224/224, +5.36 | 223/224, +3.90 | 220/224, +4.05 |
| CIFAR-100 Barlow Twins | 193/224, +1.07 | 224/224, +7.62 | 224/224, +6.46 | 220/224, +5.39 |
| CIFAR-100 MoCo | 211/224, +0.99 | 224/224, +8.75 | 224/224, +6.52 | 223/224, +5.53 |
| ImageNet50 BYOL | 224/224, +4.24 | 224/224, +8.19 | 224/224, +7.24 | 172/224, +3.01 |
| STL-10 SimCLR | 157/336, +0.43 | 336/336, +18.57 | 336/336, +9.73 | 336/336, +9.30 |
| Tiny ImageNet BYOL | 21/168, -0.49 | 168/168, +2.48 | 145/168, +1.40 | 160/168, +1.89 |

## Asymmetric noise 20–50%

| Dataset and encoder | Local vs global | Local vs MLP | Local vs strongest standard | Global vs strongest standard |
|---|---:|---:|---:|---:|
| CIFAR-100 BYOL | 206/224, +0.82 | 210/224, +5.04 | 209/224, +4.35 | 200/224, +3.53 |
| CIFAR-100 SimCLR | 55/224, -0.26 | 205/222, +3.07⁎ | 183/222, +2.16⁎ | 183/222, +2.42⁎ |
| CIFAR-100 Barlow Twins | 180/224, +0.61 | 204/224, +4.89 | 201/224, +4.14 | 190/224, +3.53 |
| CIFAR-100 MoCo | 193/224, +0.57 | 212/224, +5.95 | 207/224, +4.54 | 205/224, +3.96 |
| ImageNet50 BYOL | 222/224, +2.98 | 218/224, +6.58 | 217/221, +6.01⁎ | 165/221, +3.00⁎ |

## CIFAR-100N human annotations

| Dataset and encoder | Local vs global | Local vs MLP | Local vs strongest standard | Global vs strongest standard |
|---|---:|---:|---:|---:|
| CIFAR-100 BYOL | 56/56, +1.16 | 54/54, +8.53⁎ | 54/54, +6.57⁎ | 54/54, +5.38⁎ |
| CIFAR-100 SimCLR | 18/56, -0.27 | 48/48, +5.09⁎ | 48/48, +3.68⁎ | 48/48, +3.86⁎ |
| CIFAR-100 Barlow Twins | 52/56, +0.76 | 56/56, +7.25 | 56/56, +6.19 | 56/56, +5.42 |
| CIFAR-100 MoCo | 52/56, +0.75 | 49/49, +8.50⁎ | 49/49, +6.22⁎ | 49/49, +5.42⁎ |

## Measured coverage

Across all budgets and radius choices there are 6,085 rows. The MLP has 5,915 measurements and 5,907 rows have all five readouts. Eight rows cannot support strict 5NN. See [coverage](coverage.csv) and [retained counts](npc/strict_5nn_exclusions.csv).

CIFAR-100 uses seed zero and the four encoders. The official CIFAR-100N fine-label vector is fixed in original training order. The full clean training vector is checked before eligible rows are applied. The CIFAR test set stays clean. ImageNet50 uses BYOL and seed zero. The two supplementary datasets have clean and symmetric histories only. STL-10 has two synthetic draws. Tiny ImageNet uses the official validation set as the clean assessment set. Only STL-10 uses the fixed final MLP epoch. The other banks use a disjoint clean validation split for MLP checkpoint selection.

At 1,600 labels on ImageNet50 under 50% asymmetric noise, the original NPC AUM mask kept zero observations. Its last valid history ends at 1,500 labels. The original NPC linear classifier is shown separately in the app table.
