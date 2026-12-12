# Closest archived methods and prior art

| Related method | Quantity it changes |
|---|---|
| [Gaussian tie breaking for ProbCover](../adaptive_coverage/probcover_ties/PROTOCOL.md) | Uses the same two marginal gains with a fixed ball-to-Gaussian coefficient N+1. Gaussian gain can only break hard-coverage ties. Labels never fit a coefficient. This is the closest earlier two-kernel rule. |
| [Agreement slope](../adaptive_coverage/agreement_slope/PROTOCOL.md) | Fits a smooth agreement curve to each labeled image and its single nearest labeled neighbor. Its local derivative sets a target-specific Gaussian weight. |
| [Projected coverage](../adaptive_coverage/projected_coverage/PROTOCOL.md) | Fits one nonnegative coefficient per target to geometrically approximate hard-ball gain by Gaussian gain. Its response is coverage, independent of observed class labels. |
| [Agreement mix](../adaptive_coverage/agreement_mix/PROTOCOL.md) | Uses neighbor-label agreement to mix uncovered-neighbor counts with classifier uncertainty as target weights. |
| [Integrated support](../adaptive_coverage/integrated_support/PROTOCOL.md) | Integrates an uncovered-neighbor count across continuous thresholds, then uses the result as a target weight. |

The proposed mechanism is the observed-label calibration of a global continuous slope plus one radius jump. Fixed positive mixtures are already members of generalized coverage. Pairwise observed agreement also has published precedent. [Bae et al., Generalized Coverage for More Robust Low-Budget Active Learning](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/11051.pdf) · [Yehuda et al., Active Learning Through a Covering Lens](https://arxiv.org/abs/2205.11320) · [Wu et al., Class2Simi](https://proceedings.mlr.press/v139/wu21f.html)
