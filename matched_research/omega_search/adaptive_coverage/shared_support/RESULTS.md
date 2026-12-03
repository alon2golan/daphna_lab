# Sharing each uncovered image’s vote reduces 1NN accuracy

The vote-sharing identity held at every batch on the original graph. At 1,900 purchases, 23,194 still-uncovered images distributed exactly 23,194 votes. The direct comparison with H changes only the division by the number of neighbors.

With cosine 1NN this division lost all 170 paired budgets against H, by 1.59 accuracy points on average. It lost 0.49 to MaxHerding, 0.49 to lab U-Herding, 0.95 to 1+u and 4.50 to plain ProbCover. Only 8/170 comparisons beat all three herding controls together. Clean lost 1.13 points relative to H, symmetric 40% lost 2.15 and fixed human labels lost 1.14. The original neural five-budget study uses the same frozen purchase order. [Formula and worked example](PROTOCOL.md) · [All 200 nearest-neighbor measurements](one_nn.csv)
