# Does the example that actually serves a target resemble it?

The previous scalar counts every selected image by graph overlap. Two opposite class directions can have the same total vote. Class support ignored which example supplies the nearest-label prediction. Try a label-free modification that asks if the target's nearest representative is a good match in graph space.

Take the same three-radius shared kernel, first 100, 100-image batches and imaged-based eligibility. Let m be the original sum of squared overlaps with all previously labeled images. Let a be the nearest such image in raw feature space (earliest selection wins a tie), and let q be the square of the nonnegative part of the graph cosine between that image and the target. With disjoint orthogonal one-hot directions q is exactly one for a correct class match and zero otherwise. No observed annotation is needed to compute it.

1. **Match-adjusted count** (primary) uses 1/(1+qm) as a softer version of the scalar discount. The count only applies in proportion to match strength.
2. **Smoothed mismatch** uses 1−qm/(1+m). Think of one default vote for uncertainty and m units of evidence of which fraction q supports the current assignment.
3. **Mismatch alone** uses 1−q. This can ignore easy targets even with only one labeled example.

All three adjust only omega relative to Three radii · batch. Update only between batches. Compare against the original unit weight, scalar discount and the same fixed references. Freeze all orders without using any labels, then inspect validation results, then score 100 to 2,000 on all five banks and all matched conditions. Evaluate the primary at up to 1,400 with the MLP only if clean validation transfer improves, and record weaknesses. Compare to the earlier signed change in agreement in SPECTRAL.md which directly replaced the marginal gain based on a candidate's predicted takeovers. The present score keeps the ordinary nonnegative shared kernel marginal.

Locked order manifest SHA-256 is 5478c61b7f67ebd92c2f06fd2d873b719ce25ad66193c1d0274ee8eabbb88081. Before inspecting test scores, the primary lost 1.23 points on BYOL and 1.08 points on SimCLR validation 1NN, and also lost on the prototype check on both. Do not train an MLP on this pilot. Evaluate all three using the original 1NN test conditions.
