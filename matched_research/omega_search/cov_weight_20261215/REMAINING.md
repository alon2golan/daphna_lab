# Does the fraction still uncovered matter?

The spread-only affinity won on SimCLR and ImageNet50 but failed on BYOL. Test whether repeated credit for regions already covered explains the gap. Keep exactly the same initial images, graph, matched radii and history as in SPREAD.md up to 100. After every individual selection recompute the weight, no labels needed. For each target j let N_j be itself and its 13 nearest peers. For t in this neighborhood d_t is the number of such neighborhoods containing t. Let A be the plain binary ball graph and F the spread affinity where each covered t gives 1/d_t to j. Let O_t be one when t remains outside every selected ball including current batch. Test three rules.

1. Original F with omega_j = O_j. Stop accumulating credit once the target itself is covered.
2. F with omega_j = (sum in N_j of O_t/d_t) / (sum in N_j of 1/d_t). The fraction of votes a region has left is the chance that a vote drawn proportionally to its initial value still comes from an unseen image.
3. The second rule on A in place of F. This changes only the weight in tuned ProbCover.

Use the MaxHerding marginal gain for each affinity. The two factors (weight and uncovered gain) are nonnegative and can only decrease. This permits exact lazy greedy selection. Use the same cases, primary analysis and pass criteria as SPREAD.md, including the fixed human vector. Do not treat this as a new independent test.

Against the strongest per-budget reference including NPC on clean 1NN, using the fraction left with F won 27/42. It lost on BYOL at 11/14 and the mean there fell by 1.16 pp. Setting the weight to zero as soon as the target is directly covered won 23/42. Applying the remaining fraction to binary balls won 18/42. None improved on shared votes across banks.
