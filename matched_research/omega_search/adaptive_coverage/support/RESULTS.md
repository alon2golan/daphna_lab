# The original neural head favors counting unrepresented neighbors

The full 2×2 comparison isolates two decisions about a target's weight. Should we count the target alone or its whole neighborhood? Should every image count or only images still uncovered? Each cell below uses the same Gaussian acquisition, first 100 purchases, noise vectors and native classifier. Entries show mean accuracy differences from MaxHerding in percentage points across all 170 original budgets and conditions.

| What is counted | All images count | Only uncovered images count |
|---|---:|---:|
| Target itself | 0.00 (MaxHerding) | −1.41 |
| Target's neighbors, including itself | −2.01 | **+1.26 (H)** |

H gained 3.27 over counting every neighbor (166/170 wins) and 2.67 over counting only the target's own uncovered status (168 wins, one tie). Against MaxHerding its class-stratified 95% test-image interval was +1.02 to +1.51. The interaction between the two components was +4.68 (+4.33 to +5.02). It measures how the benefit of counting neighbors changes when already-covered images stop contributing. The interaction is a retrospective analysis of these fitted acquisition policies on the original panel. [Every factorial cell](component_curves.csv) · [Win counts and intervals](component_effects.csv)

Both complete methods changed only the target weight of the Gaussian MaxHerding marginal. Hard support gives target j one vote for each still-uncovered image in its radius. Vote support gives those images full weight and discounts already-covered images according to the agreement of their purchased labels. Each row below is the mean difference in neural test accuracy, in percentage points, over the 17 budgets from 400 to 2,000. Joint wins count budgets where the candidate beats all three controls at once. U is the lab's fixed-bandwidth U-Herding. These are discovery outcomes on one 45k split with one annotation vector per condition.

| Hard support | vs Max | vs U | vs 1+u | Joint wins |
|---|---:|---:|---:|---:|
| Clean | +1.04 | +0.25 | +0.69 | 9/17 |
| Symmetric 20% | +0.32 | −0.31 | +0.00 | 4/17 |
| Symmetric 30% | +0.77 | −0.23 | +0.20 | 3/17 |
| Symmetric 40% | +2.95 | +1.55 | +2.35 | 15/17 |
| Symmetric 50% | +1.69 | +1.73 | +1.69 | 14/17 |
| Asymmetric 20% | +1.45 | +1.82 | +0.78 | 16/17 |
| Asymmetric 30% | +1.33 | +1.46 | +1.07 | 16/17 |
| Asymmetric 40% | +1.48 | +0.81 | +1.05 | 13/17 |
| Asymmetric 50% | +1.10 | +1.47 | +0.95 | 12/17 |
| CIFAR-100N human | +0.48 | −0.25 | +0.03 | 7/17 |
| All ten, equal weighting | +1.26 | +0.83 | +0.88 | 109/170 |

Hard support beat Max individually at 148/170, U at 120/170 and original 1+u at 132/170. Plain ProbCover exceeded it by 0.35 pp overall. Five conditions met the 14/17 and 0.5 pp thresholds against each comparator. Four also had at least 14 simultaneous wins. The asymmetric-40 result illustrates the distinction. Its budgets missed different individual references, leaving 13 simultaneous wins.

Vote-discounted support averaged +0.25 vs Max, −0.19 vs U and −0.13 vs 1+u on the neural endpoint, with 52/170 joint wins. On cosine 1NN it gained +1.40, +1.41 and +0.94 respectively, with 151/170 joint wins. Both methods trailed plain ProbCover at every 1NN checkpoint in the 400–2,000 range. Model choice changes the ranking.

The paired test-image intervals average each image's correctness difference across budgets before estimating uncertainty within its clean test class. For hard support versus U, the 95% intervals are +0.31 to +1.30 at asymmetric 40%, +1.11 to +1.99 at symmetric 40%, −0.16 to +0.66 on clean and −0.67 to +0.16 on human labels. They condition on these acquisitions and training runs. The separate confirmation changes annotations and head seeds. [Exact weights](PROTOCOL.md) · [All measurements](accuracy.csv) · [Paired intervals](paired_intervals.csv) · [Independent protocol](../support_confirmation/PROTOCOL.md)

Which U implementation is used matters on clean. H beat MaxHerding, the authors’ released adaptive-bandwidth U and old 1+u **together at 16/17 clean budgets**, with respective means +1.04, +0.58 and +0.69 points. With the lab’s fixed-bandwidth U the joint count was 9/17 and the U gain was +0.25. Plain ProbCover led H by 1.21 on clean. With released U, the ≥0.5-point and ≥14/17-wins-per-reference thresholds held on clean, asymmetric 20/30/40% and symmetric 40/50%. All 170 budgets use the original native head. The released selector changes cold start, bandwidth and candidate cap. The lab comparison isolates the target-weight change at its fixed kernel. [Both reference trios and every condition](../uncertain_uncovered/scorecard.csv) · [Independent released-U test](../published_uherding/confirmation/PROTOCOL.md)

Against the original base JS and broadcast-JS weights, H gained +1.25 and +1.27 pp over the 170 native classifier comparisons, winning 143 and 147 respectively. H gained +1.92 versus released TypiClust (155/170), and trailed genuine NPC and Weighted NPC acquisition histories on the same native head by 0.43 and 0.65 points. Those algorithms each use their own published acquisition rules. [Base JS definitions and controls](../../all_label/HERDING.md) · [NPC protocols](../published_npc/README.md) · [TypiClust measurements](../partition/published_typiclust/accuracy.csv)
