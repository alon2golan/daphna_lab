# Choosing a single radius from the current budget reduced native accuracy

The adaptive rule gained 0.42 accuracy points over its fixed-average-radius control across the 50 paired neural comparisons, winning 30. It lost 1.80 points to the original 0.65-radius H and won 3/50. Against MaxHerding it lost 0.45 (18/50), against lab U it lost 0.92 (8/50), and against original 1+u it lost 0.85 (7/50). Against published ProbCover it lost 2.28 (5/50).

The adaptive schedule beat the fixed-average-radius control by 0.77 points on clean (4/5) and 0.85 points on fixed human CIFAR-100N (5/5). None of the ten settings reached the prespecified native threshold across all five controls. The complete 400-row cosine 1NN comparison is available independently. [Paired accuracy and wins](summary.csv) · [100 native fits](accuracy.csv) · [All nearest-neighbor results](one_nn.csv) · [Exact rule](PROTOCOL.md)
