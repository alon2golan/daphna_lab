# Can the scalar count work without graph eigenvectors?

The intermediate selector without the agreement multiplier preserved 14, 14 and 12 clean wins on SimCLR, Barlow Twins and ImageNet50. It still used the spectral coordinates to count labeled support. Remove that last dependency. Compare three weights on the same split votes F=A P where P sends each covered image's unit credit to the targets that list it as one of 13 neighbors or self. Each column of F corresponds to one target. Keep the original radii, selected first 100, unmodified gain formula, all 49 settings and 20 budgets. The only change is the weight after each batch. Preserve the original all-label cosine 1NN benchmark, paired fixed CIFAR-100N and clean test labels.

1. Count already labeled centers covering each target. Set omega to 1/(1+count).
2. Use the same count averaged over local contributors in proportion to their weights in P. This is the number of prior labels covering a randomly drawn contributor in expectation. This is the main simplification.
3. Use the total shared credit contributed by previous selections to j, i.e. the sum of F_ij over labeled i with no averaging. Set omega to 1/(1+credit).

The two earlier controls are unit weights and the scalar count in spectral coordinates on exactly the same affinity. Test against the stronger fixed controls and both immediate parents.
