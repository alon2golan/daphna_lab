# Residual support inside MaxHerding

Use the published ProbCover neighborhood (distance <0.65 on unit BYOL; self counted once). Both arms still buy the next image by the original Gaussian MaxHerding marginal score. A hard radius only enters the target weight. For each target t let n_tc count already bought centers of observed class c whose radius balls contain t. Let s_t be the sum over c.

* Hard residual support: R_t = 1[s_t=0]. For target j, omega_j = sum_{t in B(j)} R_t. This is the number of still-uncovered targets j itself could represent. Plain ProbCover would maximize that number directly. Our rule weights Gaussian coverage of targets with that value.
* Vote-discounted residual support: let m_t be the difference between the top two observed vote counts at t (zero if empty or tied). Compute T = sum_t choose(s_t,2), D = T - sum_tc choose(n_tc,2). Let q=(1+D)/(2+T). Now R_t = q^m_t and use the same sum for omega_j. Each extra vote in the lead discounts residual demand by q. q estimates disagreement in the current acquired cohort, with a one-count correction on each outcome. Low disagreement emphasizes targets with no clear nearby representative. High disagreement preserves demand for additional evidence. q measures local observed disagreement, including genuine class boundaries. It is not an estimate of the dataset's annotation corruption rate. The discount on a nonunanimous vote gap is a modeling choice.

For unanimous votes, q^s gives the probability that all s votes fail under an independent failure model with failure probability q. The actual experiment does not assume failures on neighboring images are independent. Weights are frozen for every 100 picks, first 100 shared with MaxHerding. A zero weight vector uses unit weights. Acquisition sees only purchases. A given dataset name or noise percentage never selects the policy. Both full-pool arms evaluate all purchases with native MLP and 1NN. The other fixed-degree arms quantify what happens when all residuals are one. [ProbCover](https://arxiv.org/abs/2205.11320)

## A batch objective for the uncovered-neighbor rule

Let L be the paid set at the start of a batch, O the images L leaves uncovered, and A the images chosen so far in that batch. Write c_j(S) = max_{i in S} K(j,i). Raw H greedily increases the following nonnegative objective:

    F_L(A) = sum_{t in O} sum_{j in B(t)} [ c_j(L ∪ A) − c_j(L) ].

For a possible next image i, change the order of summation. Its marginal gain is exactly Σ_j H_j [K(j,i) − c_j(L ∪ A)]₊. Each still-unrepresented image gives one vote to every neighbor. Buying i earns that vote in proportion to how much closer i is to the neighbor than its best existing representative. This differs from counting every neighbor, weighting only the uncovered image itself, or selecting the maximum hard count as in ProbCover.

Each additional purchase can only increase c_j, so the marginal gain of a fixed i can only decrease. With the votes frozen for 100 picks, ordinary greedy selection obtains at least 1−(1−1/100)¹⁰⁰ of the best 100-image batch's improvement in F_L. The calculation applies separately at each batch boundary. Classification accuracy is tested empirically. The measured four-arm comparison isolates the contribution of counting and the uncovered mask. [MaxHerding, proposition 2](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/11051.pdf) · [Matched mechanism comparison](RESULTS.md)
