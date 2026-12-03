# Gaussian tie-breaking did not improve published ProbCover overall

Using Gaussian coverage to break exact ties in the published ProbCover rule changed native accuracy by −0.046 points, with 69/170 strict wins. Asymmetric 30% gained 0.63 (13/17), clean lost 0.08 (5/17), and symmetric 50% lost 0.95 (0/17). The 1NN difference was −0.54 (42/170). Both arms used all purchases, the identical native classifier and the original ProbCover cold start.

Against MaxHerding this variant gained 1.56 native points at 150/170 budgets, and against released U-Herding it gained 1.94 at 162/170. The change being tested concerns tie-breaking inside ProbCover. Its own unit-weight published reference remains the comparison that isolates this change. [Exact algorithm](PROTOCOL.md) · [All measured classifiers](accuracy.csv)
