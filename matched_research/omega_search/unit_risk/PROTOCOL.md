# Risk-only coverage

Test the existing nearest-label bootstrap instability u, defined in ../weights, as the complete target weight. The direct comparison with the existing bootstrap-herding arm changes omega from 1+u to u. All-zero uncertainty yields uniform weights. The first 100 labels are always the same. Conditional on u representing the probability that a target is at risk, expected coverage of at-risk targets is sum_j u_j max_i S_ji. This interpretation treats predictive instability as a surrogate probability.

Use the existing 5,000-row pools 20261129, 20261130 and 20261201, native coverage, fixed stored noise vectors and cosine 1NN. Pair each row to the recorded MaxHerding and 1+u trajectories by pool digest, seed, budget, and condition. Compare clean, symmetric 20/30/50%, asymmetric 20/30/50%, and fixed human CIFAR-100N as four domains. Primary budgets are 400, 800, 1200, 1600 and 2000.

Before computing the score, set the follow-up gate on the initial three pools to at least +1 pp mean versus MaxHerding and +0.5 pp versus 1+u in a domain with most comparisons positive. If passed, test two previously unused 5,000-row pools (20261202, 20261203), independently generated synthetic annotation draws and fixed human annotations under the same conditions. Advance this setting to the original full-pool classifier pipeline only if the same gains replicate.
