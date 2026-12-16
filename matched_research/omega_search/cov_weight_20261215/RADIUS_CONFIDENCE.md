# Does every representative give equally reliable pseudo-labels?

The raw training-only graph agreement optimized on the existing seven-point grid chose the largest radius available on all four CIFAR encoders. Smaller balls won more often there. The global mean-degree criterion lost every ImageNet50 budget. Test whether the graph criterion overestimates the chance that a far or ambiguous representative has the target's class.

Keep the seven original candidate radii, the ordinary ProbCover trajectories and the leave-self-out training assignments. Within a batch of m labels, for each eligible target j let s be its closest other selected representative, a_js the positive part of the cosine between its spectral direction and the target's, and K_js the MaxHerding affinity exp(−d_js²). Three predetermined criteria:

1. **Distance** uses the average of a_js K_js. The product rewards both local proximity and agreement in graph space.
2. **Consensus** uses a_js times ||mean z_t||² for the 13 raw neighbors of s. For unit directions the latter is the expected cosine of two independently sampled neighbors. This tests confidence at the representative, with no threshold.
3. **Distance only** uses K_js alone as a component control.

Average over the entire training pool and the 14 budgets, then fix the maximizing radius for the entire bank, breaking ties toward smaller radii. Use only the unweighted ordinary selector to calibrate each bank. Do not mix criteria per bank. Freeze predictions of all new settings before testing any outcomes. Reuse existing hashed orders when the radius matches. Score the same fixed annotation vectors, including the official aligned CIFAR-100N condition before subset selection, and the original clean test labels.

## Radius mixtures

Distance, consensus and distance-only also tend to select the largest tested CIFAR radius. Before scoring them, add the original unweighted radius mixtures from AVERAGE.md and test the same scalar discount on them. Use the whole original grid in one version and the middle three radii in the other. This is a sensitivity check using an existing grid designed in earlier work. It does not remove the grid or its earlier test-informed choices. Compare with the exact matched ordinary mixture and the unit-weight version, as well as the three main references including the strongest prior fixed plain PC. Report all five variants without selecting a different one for each bank.

Freeze before testing any additional trajectory. mix_lock.csv digest bb3897a3c8b5db3877e724dfccdae3b01c174c969c70be6f48f4cc099396d413. mix_criteria.csv digest 94aaad23b801422ac4ab7e6f480262b6f794a3d8761f8e72b7355a402d061e91. Distance and consensus pick 0.825 on ImageNet50 and the raw Gaussian control picks 0.800. All three choose 0.700 on the CIFAR banks except for consensus on MoCo at 0.675.
