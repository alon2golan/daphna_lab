# Which image receives a disputed vote?

The previous loss on MLP came with many pairs of close training images bearing conflicting labels. A second label near a questionable example helps only at targets where that label will be the new nearest neighbor. A new center can be **outside** the existing ball and still take over predictions in the intersection of two balls. Preserve the overlap but avoid near duplicates in the labeled set.

The main arm changes only candidate eligibility in closer disagreement. Keep the same disagreement weights D, first PC batch, fixed radius r per bank, 100 at a time, strict improvement in target distance and the same classifier. Denote by O_i one if candidate i has no previous labeled example in its ball. Multiply its entire marginal gain by O_i, equivalently restrict the choices to those i. This requires no additional pairwise distances. For any formerly covered target j the triangle inequality implies that a successful takeover by an outside candidate requires r < d(i,L) ≤ d(i,j)+d(j,L) < 2d(j,L), up to the threshold convention. Very close targets are protected. Example on a line with a label at 0 and radius 1, a target at 0.8 can switch to a candidate at 1.2. A target at 0.4 cannot.

1. Outside. Check the center against previous completed batches only.
2. Separated. Check the center against every previously chosen image, including pending choices in the same batch after the common first 100. This approximates greedy packing with a common exclusion radius.
3. Ordinary PC plus the static center check, with ordinary uncovered votes. This differs from published PC by just the eligibility of centers after batch one.
4. Ordinary PC plus disagreement only on still-uncovered targets. This is the earlier PC vote weight rerun at these radii. Every eligible image remains available. This changes only omega in the original PC acquisition.

Keep the old parent, membership checks, 20% and 50% symmetric and official CIFAR-100N pilot conditions, then screen with the identical validation cuts as [the first test](REVISIT.md). Select the better of outside and separated by worst mean improvement over PC on the two validation heads and three banks. Run all eight original noise vectors and the shared clean test, keeping the selected schedule unchanged across banks and budgets. Run the unchanged 300-epoch MLP at 400/800/1,400 on the pilot. Measure the observed-label conflict and membership differences. No training truth enters any choice, including among pending examples.

At 05:58 IST the 32 pilot paths were frozen under SHA-256 b9ec3617fa32a947c0d9c1d43cf06c9cd06e21f41ee392e30acf72f12f49fc5a. Before checking their test accuracy, validation chose **separated**. Its worst gain was −0.173 points against −0.384 for outside. Both minima occurred on the BYOL prototype classifier. The winning 1NN differences were +2.680, +1.104 and +2.436 on BYOL, SimCLR and ImageNet50 respectively. The winner advances even though its worst difference was negative.

There were 21 remaining orders. Their second manifest SHA-256 before test scores was feffb8300e4727af721f19493fab10510f4f12b9f6fcc6ad891f7fb3d7997418.
