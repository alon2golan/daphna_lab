# Published ProbCover on the two held-out pools

All 40 native classifiers and 160 cosine 1NN budget observations completed. The primary human-label result failed replication. Outer H(1+u) gained +1.07 pp on the first pool and lost 0.33 pp on the second. No condition met the frozen gate on both pools for any of the three candidates. Clean favored published ProbCover throughout, while symmetric 50% changed sign. Every entry below gives the mean native accuracy difference against the independently reconstructed paper ProbCover order and the number of strict wins at 400, 800, 1,200, 1,600 and 2,000 labels.

| Condition | Pool | Plain H | Center H(1+u) | Neighbor H(1+u) |
|---|---:|---:|---:|---:|
| Official CIFAR-100N | 20261207 | +1.45 (4/5) | +1.07 (4/5) | +1.07 (4/5) |
| Official CIFAR-100N | 20261208 | −0.70 (2/5) | −0.33 (2/5) | −0.53 (2/5) |
| Clean | 20261207 | −1.28 (0/5) | −1.55 (0/5) | −1.53 (0/5) |
| Clean | 20261208 | −0.84 (1/5) | −0.75 (1/5) | −0.59 (1/5) |
| Symmetric 50% | 20261207 | −1.82 (0/5) | −1.72 (0/5) | −1.87 (0/5) |
| Symmetric 50% | 20261208 | +1.73 (5/5) | +1.06 (4/5) | +1.42 (5/5) |
| Asymmetric 40% | 20261207 | −1.13 (1/5) | −1.93 (0/5) | −1.46 (0/5) |
| Asymmetric 40% | 20261208 | −0.38 (1/5) | +0.33 (4/5) | −0.34 (1/5) |

With cosine 1NN, the center placement lost on human labels by 2.28 and 2.68 pp, with 0/17 strict wins in either pool. The two held-out pools share 35,576 images and use the same human annotations and clean test set. [Native paper reference](accuracy.csv) · [All 1NN checkpoints](one_nn.csv) · [Budget-by-budget comparisons](paired.csv) · [All results by pool and condition](summary.csv) · [Registered design](PROTOCOL.md)
