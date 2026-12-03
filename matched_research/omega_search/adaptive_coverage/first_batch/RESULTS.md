# Starting H from zero did not close the BYOL 1NN gap

The density-weighted initial batch shared 19/100 images with MaxHerding. Clean 1NN after buying them scored 40.43%, versus 40.69% for the original first 100 and 45.63% for released ProbCover. Between 400 and 2,000 labels the first-batch-only change averaged −0.17 points versus MaxHerding across all ten conditions.

Applying H from an empty set averaged +0.77 versus MaxHerding, +0.77 versus lab U-Herding and +0.30 versus 1+u, with 96/170 joint wins. The original common-first H trajectory had 121/170. Using H in the first batch cost 0.34 points relative to that direct control across the full grid. Clean lost 0.28 points on average, and symmetric 50% lost 1.79. Both initial policies saw the same features and purchased-label budgets. [All 400 new checkpoints](one_nn.csv) · [First-batch identity](first_identity.json).

All 100 native neural fits are complete. Starting H from empty lost 0.27 points against H with the original first 100, winning 23/50. Against MaxHerding, lab U and original 1+u, it gained +1.09, +0.62 and +0.69, with 28/50 joint wins. Changing only the first batch, then returning to unit weights, gave −0.02 vs Max and 11/50 joint wins. The first-batch change missed the advancement rule on clean and in both complete noise families. [Native measurements](accuracy.csv)
