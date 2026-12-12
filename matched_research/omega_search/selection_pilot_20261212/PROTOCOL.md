# Giving isolated images a vote in ProbCover

## Motivation and limits

The original ProbCover radius of 0.65 leaves 15,281/45,000 BYOL, 20,233/45,000 SimCLR and 38,349/57,847 ImageNet50 images with only their own center. Every one of these images remained outside coverage after 1,400 ordinary selections. Their only direct marginal score is one. Archived clean class counts describe completed selections and are never inputs to this method. Class imbalance alone cannot explain why ProbCover wins so often on CIFAR.

## Frozen experiment

One change to [ProbCover](https://arxiv.org/abs/2205.11320) is the vote of each training target in the ordinary count of newly covered images. Use the original first 100. At each subsequent batch start, assign one vote to each uncovered target. For a target t with only itself as a possible center, take its 13 closest other eligible training images. Keep only uncovered ones which can be covered by at least one center other than themselves. Call these recipients S(t). If there are any, split t's vote equally among them, leaving zero at t. Otherwise keep it at t. All other uncovered images retain their original vote. An image can also receive votes from others.

For the set D of isolated targets with at least one recipient, and uncovered indicator O, this gives

    omega(j) = O(j) − 1[j in D] + sum over t in D of 1[j in S(t)] / |S(t)|.
    pick i maximizing sum of omega(j) over all currently uncovered j in the original ball of i.

Example with one isolated t and two eligible recipients a and b gives weights 0, 1.5 and 1.5. Once a is covered only b can contribute again in this batch. The original ball still determines actual coverage. A proxy does not label or formally cover t. Its neighbors can have a different class.

Each row of the assignment has sum one. The objective within the batch equals the expected number of represented votes if each image is assigned independently to a uniform recipient. A candidate gains the sum of exactly the votes whose recipients it newly covers. This preserves total vote mass, and each new selection can only decrease the gain of every other center. This expectation is over proxy assignments, with no assumption of accuracy. Recompute only between batches. The earlier radius-normalized study split every vote inside its own ball, keeping an isolated vote in place. Here those are precisely the votes that can move beyond the radius.

The control sends the same isolated votes to any uncovered member of the 13, including other isolated images. Both use the same radius, candidate set, batch size, tie order, test labels and classifier. Verify the 1,400 original ordered IDs by unit replay, and record differences in sets at each budget. No oracle labels or validation or test features are available to the selector.

## Decision

This is exploratory follow-up on previously inspected banks. Compare both against original ProbCover, the strongest of MaxHerding, full-pool classifier U-Herding and ProbCover per cell, and the eight existing paper controls where complete. Clean is primary. Compare raw cosine 1NN each 100 through 1,400. Run the original seed-zero 300-epoch MLP at 100, 400, 800 and 1,400 for both regardless of 1NN. Include clean and symmetric and asymmetric 20, 30, 40, 50 percent on all three original feature banks, plus separately official CIFAR-100N on both CIFAR banks. Verify the entire 50,000-row clean training label vector and official human label hash before subsetting, and use the original clean test labels. A condition passes the MLP screen with 3/4 strict wins, +0.50 pp mean against the per-budget best three including the common initial batch, and positive gain over unrestricted recipients. Expand for a clean pass or a pass at three rates of one noise family. The full target is 12/14 wins and at least +0.50 pp mean on each bank in the same regime. Single seed, repeated benchmark use and additional control methods limit any generalization claim.
