# Does giving a center credit for itself affect acquisition?

A selected image is necessarily its own perfectly represented example, but the test set is separate. Explore two ablations of the shared credit matrix F=BP. For the first, set F_ii to zero. This prevents an image receiving credit for representing itself as an evaluation target. For the second, set B_ii to zero before sharing. That removes the image's contribution to every neighborhood. They agree for plain ProbCover. Verify that a zero vote from a candidate to its own target need not erase any other incident edges. Use the original frozen radii of the five-bank comparison for all variants so the direct causal comparator remains unchanged. Include all earlier stronger controls. Keep the same fixed 13 peers, agreement factors and all cases. No test-time changes to classification.

## Result

Removing the target or its vote wins 46/70 (+0.28 pp) and 45/70 (+0.27) for directed, 45/70 (+0.18) and 44/70 (+0.19) for mutual. Plain without self wins 11/70 (−0.50). Relative to the [updated comparison](GRID.md), no change consistently improves the existing rule.
