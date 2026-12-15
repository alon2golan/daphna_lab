# How many alternative centers could do the same job?

Before looking at scores, freeze a target weight that uses only the original fixed ProbCover ball. Let d_j be its size including the image itself, n the number of eligible training images and m the number already selected. Imagine m other centers drawn uniformly with replacement from the full pool. The number X_j covering j is binomial with m draws and probability d_j/n. Giving a covering candidate an equal share among centers that could stand in for it gives the expected share

    omega_j = E[1/(1+X_j)] = [1-(1-d_j/n)^(m+1)] / [(m+1)d_j/n].

The equality follows by integrating the probability generating function over [0,1]. This is a hypothetical random baseline. The real labels are acquired greedily. Initially the share is one. The weight shrinks faster for images with many alternative centers. Two controls use P(X_j=0) and P(X_j>0). The first tests whether only outright misses matter and the second takes the opposite direction by favoring regions a random reference would reach.

Keep the first 100 choices of each parent. Freeze the weights per 100-label batch. Apply only this weight to ordinary ProbCover or the full original Gaussian MaxHerding. Check the parent orders at all 2,000 labels. The primary test is clean 1NN at 100 to 1,400 on the original three banks with their paired radii. Report the stronger references as well as the paired parent. Include the full synthetic grid and checked official human-label vector. Reuse one order per rule because no labels enter the weights. Require at least 12/14 and +0.5 pp against the three main controls on each starting bank before claiming transfer.

## Result

On clean 1NN the expected share won only 10/42 (−0.13 pp) over paired ProbCover and 15/42 (−0.09 pp) over paired MaxHerding. The miss and hit variants won 15 and 12 over ProbCover (−0.07, −0.35) and 14 and 11 over MaxHerding (−0.19, −0.83). None meets the criterion even against its own parent. See spread.csv and Matched radii in the ablation page.
