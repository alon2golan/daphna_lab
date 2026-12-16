# CovHerding target weights · December 15

The [main comparison](http://127.0.0.1:18510/covherding) has nine variants and four references. The [ablation page](http://127.0.0.1:18510/coverherding-ablation) has the new methods. Choose **Accuracy vs. reference → ProbCover → Scorecard → Cosine 1NN** to inspect the paired gains and repetition studies. The [formula sheet](../../../vast_herding_dashboard_20261120/COVERHERDING_ABLATION.md) gives every weight and its parent.

## December 16 · Repeated label pairs and radius checks

[Results and protocol](CONFLICT_REPEAT.md) · [Five draws in Streamlit](http://127.0.0.1:18510/coverherding-ablation?study=closer-pairs). Closer disagreement beats the strongest of the three geometric families in 149/168 symmetric 1NN comparisons (+3.65 points) after including the finer fixed radii, and 140/168 (+3.12) when ProbCover gets seven radii per draw and budget. The new pair discount fails its high-asymmetry test. The original method loses under the MLP check and against the expanded set including NPC.

## December 16 · Graph prediction and replacement chances

[Weight only](SPLIT_TRANSFER.md) freezes the first 100 for each kernel. The graph weight helps MaxHerding by 0.278 points and hurts ProbCover by 0.155 on clean 1NN. The shared-vote combination wins 38/42 when the first batch is fixed. [Open the matched comparison](http://127.0.0.1:18510/coverherding-ablation?study=weight-transfer).

Open [Feature split](http://127.0.0.1:18510/coverherding-ablation?study=graph-prediction) for the clean 1NN result. [Graph prediction](VIEW_SPLIT.md) changes only the visual cosine in the fixed mix. It wins 41/42 (+0.757 points) vs the strongest MaxHerding, U-Herding or fixed ProbCover control at each budget, 40/42 when including NPC, 38/42 with the seven-radius comparison and 33/42 with the wider method set. These are separate checks. The same selections win 22/42 (−0.190) with the MLP. [Paired scores](view_split_paired.csv) show the gain over the fixed mix itself is just +0.030 under 1NN. **80% subsets** compares smaller pools. Here Graph prediction beats ball coverage on average in 15/15 pools but the parent in only 7/15.

Open [Replacement chances](http://127.0.0.1:18510/coverherding-ablation?study=replacement-chances). Use the Selector menu to compare [two chances](TWO_CHANCES.md) with one chance under both first batches, [total vote weights](BALL_SHARE.md) in full Gaussian MaxHerding and [nonlinear consensus margins](MARGIN_SHAPE.md). These do not resolve transfer across classifiers. All new comparisons are confined to **coverherding ablation**.

## December 16 · Target priors and the starting batch

Open [coverherding ablation](http://127.0.0.1:18510/coverherding-ablation) → **Support normalization → Target priors**. [More agreement](PEER_DIVERSITY.md) wins 39/42 clean 1NN budgets over the three main families, but its isolated effect is +0.015 points. [Path ratio](PATH_IMPORTANCE.md) fails to improve the parent. For [Mix start · disagreement](AVAILABLE.md), set Selector to **Disagreement · noisy labels** and see **Scorecard**. It wins 156/168 symmetric-noise 1NN comparisons (+3.51 points) after averaging three matched draws. The starting batch alone adds +0.02 points. Adding NPC to the comparison or checking MLP reverses the result. These are exploratory comparisons. The nine-variant main tab is unchanged.

## December 16 · Two views

Open [coverherding ablation](http://127.0.0.1:18510/coverherding-ablation) → **Support normalization → Original pools → Two views**. [Both corrections](VIEW_VOLUME.md) uses the graph volume of a selected image to scale both graph and visual overlap. Clean 1NN beats the strongest MaxHerding, U-Herding or fixed ProbCover control at 39/42 budgets (+0.749 points), 37/42 with NPC included and 31/42 on the wider comparison. The same method wins 23/42 with MLP (−0.077) and 68/168 on symmetric 1NN (−0.125). Its gain over our simpler [Fixed 50/50 mix](VIEW_AVERAGE.md) is +0.021 on the full pools and +0.039 on the 15 smaller pools, with only 8/15 subset wins. Both approaches beat the best ball coverage on average in each of the 15 smaller pools. Prefer the simpler mix until independent evidence favors the correction.

The Scorecard includes the individual Fermat controls, paired uncertainty estimates and tests of [two other ways to average](VIEW_AVERAGE.md) and [two covariance transforms](VIEW_METRIC.md). **80% subsets** shows separately rebuilt training pools. Keep these findings limited to clean 1NN. Selection changed and the evaluation heads stayed fixed.

## December 16 · Class rank and learned similarity

In [coverherding ablation](http://127.0.0.1:18510/coverherding-ablation) choose **Uncertainty weights → Class rank → Scorecard**. [Ranking within a predicted class](CLASS_RANK.md) wins 39/42 clean 1NN comparisons against the strongest of MaxHerding, U-Herding and fixed ProbCover (+0.593 points). It effectively ties Immediate discount (−0.007), loses 1.326 points on ImageNet50 with MLP, and fails at 20% and 50% symmetric noise. Two cheaper predictors fall short on ImageNet50. [Learning the mix](PAIR_MIX.md), under **Support normalization**, also fails to improve the simpler fixed 50/50 mixture.

## December 16 · Center uncertainty, two rounds and repeated support

In [coverherding ablation](http://127.0.0.1:18510/coverherding-ablation) choose **Uncertainty weights → Center vs. target** or **Two consecutive rounds**, then **Scorecard**. Each option changes which images are labeled. On clean data [Center only](ENDPOINT.md) beats the strongest reference at 24/28 CIFAR MLP checkpoints (+0.80 points) but only 2/14 on ImageNet50 (−0.61). [Two-round margin](TEMPORAL_MARGIN.md) wins 26/42 clean comparisons with each head. With human labels, Center and target and Two-round margin win 26/28 and 25/28 under 1NN, falling to 4/28 and 3/28 when including NPC. The 20% and 50% symmetric noise screens failed for both methods.

For [the feature-only test](REDUNDANCY.md) choose **Support normalization → Original pools → Repeated support**. Expected repeats wins 38/42 against the three reference families under clean 1NN (+0.56 points) but only 18/42 against Immediate discount (−0.04 points). Keep Effective dimension as the stronger candidate for clean 1NN. The original nine methods and their four controls remain on the main page.

## December 16 · Support normalization

The [fixed means and 25 rebuilt training subsets](MASS_MEANS.md) check the need for adaptive weighting. Effective dimension wins against ball coverage on average in all 25 clean subsets and vs Immediate discount in 20/25, with a slight loss to Immediate on CIFAR-100 BYOL. The arithmetic midpoint comes within 0.02 points overall. These subsets have no new MaxHerding or U-Herding controls.

Choose **Support normalization → Original pools → Effective dimension** in [coverherding ablation](http://127.0.0.1:18510/coverherding-ablation). The [partial correction](MASS_SHRINK.md) to [Equal source](MASS_BALANCE.md) wins 38/42 clean 1NN checkpoints (+0.67 points) across CIFAR-100 BYOL, CIFAR-100 SimCLR and ImageNet50 BYOL. It averages +0.07 vs Immediate discount and loses slightly to it on both CIFAR banks. With MLP it wins 17/42 (−0.30) against the strongest of three, and under 20–50% symmetric noise with 1NN it wins 63/168 (−0.24). See the [split pools](MASS_HALF.md), [transfers to ordinary MaxHerding and ProbCover](MASS_DIRECT.md) and separate [confidence rules](RESOLVED.md). This is an exploratory clean 1NN candidate.

## December 16 · Uncertainty weights

Choose **Uncertainty weights** in [coverherding ablation](http://127.0.0.1:18510/coverherding-ablation). [Results and reproduction](SCARCE.md) compare Confidence share, Equal share, [Class pair and Winner only](CLASS_PAIR.md) with their acquisition parent and the strongest reference. Clean MLP improvements on SimCLR did not transfer to both other banks. On the separate human-label comparison Class pair won 22/28 MLP budgets, gaining 0.71 points, and 10/28 with 1NN. [Symmetric noise](SCARCE_NOISE.md) includes the paired 20% and 50% checks and the U-Herding order audit.

## December 16 · Ball weights and disjoint halves

Open **coverherding ablation → Ball weights → Shared votes → Scorecard**, then switch to **Disjoint halves**. [Poisson share](COVER_CHANCE.md) reaches 40/42 clean 1NN wins (+0.60) on the original primary pools. It wins 17/42 with MLP (−0.41), and replacing Positive square contributed only −0.01 on 1NN. [Rebuilding the selectors on six disjoint halves](HALF_POOL.md) produced 66/84 clean wins with fixed radii and 54/84 when ProbCover gets its strongest of seven radii at every budget. The [overlap decomposition](OVERLAP_PARTS.md) shows why we kept the simpler Positive square control. The [ball agreement experiment](BALL_REPAIR.md) tested only the weights on plain MaxHerding and ProbCover.

## December 16 · Consensus margin and published U-Herding

[Calibrated margin and two-classifier comparison](CONSENSUS.md). Use **Calibrated margin → Scorecard** for the updated comparison of 20 rules. The 70 added MLP controls on published U-Herding selections supersede the earlier MLP summaries below for these budgets. Consensus margin wins with both heads on 22 of 42 clean budgets. Its strong SimCLR result does not hold on ImageNet50.

## December 16 · Immediate product

[Timing and uncertainty](SUPPORTED_VOTES.md). Open **coverherding ablation → Vote uncertainty → Comparison → Immediate product**. Combining feature uncertainty with the immediate discount improved clean ImageNet50 MLP by +1.21 points over the same discount without uncertainty. The gain over the existing batch product averaged +0.001 MLP points across the primary banks. Changing timing alone produced little improvement.

## December 16 · Angular overlap and revisiting neighborhoods

[Clean and noisy results, paired checks and reproduction](REVISIT_RESULTS.md). Open **coverherding ablation → Angular overlap** for the immediate graph weights or **Revisiting neighborhoods → Symmetric 50%** for the three noisy pilots. Positive square wins 39/42 clean 1NN checkpoints against the three reference families on the three primary banks. Its gain over its own parent is only +0.01 points. It loses all 14 ImageNet50 MLP comparisons against the strongest reference.

## December 16 · Vote follow-ups

[Results, formula, limitations and reproduction](VOTE_RESULTS.md). Open **coverherding ablation → Vote uncertainty → Vote follow-ups → Immediate timing** for clean 1NN and **Shortlist** for symmetric noise. The main CovHerding page remains the nine original variants and four references. Compare BYOL to both 0.60 and 0.65 ProbCover in this newer MLP check.

## December 16 · Feature votes with discount

In [coverherding ablation](http://127.0.0.1:18510/coverherding-ablation) choose **Vote uncertainty**. [Results and formulas](EVIDENCE_RESULTS.md) cover the seven weight tests, direct transfers and 300-epoch MLP checks. The combined weight wins 34/42 clean 1NN comparisons and 30/42 MLP comparisons against the strongest of the three reference families on BYOL, SimCLR and ImageNet50. On the unchanged shared kernel the main incremental gain is with the MLP.

## December 16 · Class votes and pending selections

[Results and reproduction](CLASS_RESULTS.md) for **coverherding ablation → Shared votes + discount → Target agreement**. In **Within batch**, the guarded rule wins 38/42 clean 1NN budgets (+0.66 points) against the three reference families across BYOL, SimCLR and ImageNet50. Its additional gain over immediate is +0.06. The ImageNet50 neural and symmetric-noise results remain weak. **Original kernels** isolates the direct change of weight on MaxHerding and ProbCover.

## December 16 · Immediate CovHerding

Open [coverherding ablation](http://127.0.0.1:18510/coverherding-ablation) → **Shared votes + discount** → **Radius and weight**. The three-radius rule updates the target discount as soon as each training image is selected. On clean 1NN the method wins 38/42 against the strongest of MaxHerding, U-Herding and fixed ProbCover across CIFAR-100 BYOL, SimCLR and ImageNet50 BYOL. [Findings and reproduction](IMMEDIATE_RESULTS.md) include the mixed validation and classifier results, the 25 smaller pools and the gap between expected and single-draw noisy accuracy.

## December 16 · Shared votes + discount

Start in **coverherding ablation → Shared votes + discount → Scorecard**. The [full results and reproduction guide](DIRECTION_RESULTS.md) cover the simple target weight, both fixed-radius comparisons, prior validation settings, 25 smaller pools and matching MLP fits. On clean 1NN, the scalar rule beat the highest of the three main references at 57/70 checkpoints (+0.52 pp). The gain is concentrated on SimCLR, Barlow Twins and ImageNet50. It does not carry over consistently to the MLP.

## December 16 · Vote balance and the classifier check

Open **coverherding ablation → Vote balance**. Use **Target weights** for [coverage and discounting](SUPPORT_MASS.md) and [missing classes](REPRESENTED.md). **MLP check → Scorecard** compares exact labeled sets with both classifiers. [Repeated coverage](HEAD_CHECK.md) reduces how often an incorrect annotation controls a 1NN prediction but leaves the trained MLP with many nearby conflicting labels. The two-observation limit recovers much of the MLP loss but still lags on ImageNet50 and SimCLR. [Changing provisional class votes](GRAPH_VOTE.md) did not improve the original rule. Clean [peer advantage](PEER_ADVANTAGE.md) and [MaxHerding rank](BEAT_RANDOM.md) missed the stronger controls. No across-dataset SOTA conclusion.

## December 16 · Separate acquisition and classifier effects

Open **coverherding ablation → Closer votes**. On three [fresh symmetric label draws](FRESH_GAP.md) the two ProbCover disagreement rules beat the stronger of MaxHerding and fixed ProbCover controls at 149 and 150 of 168 checkpoints (+4.49 and +4.41 pp). Use **Fresh draws** to see these partial comparisons. The original 49-setting panel includes U-Herding and NPC. On **MLP check**, smoothed votes won 29/30 with all-label 1NN but 1/30 with the CPU MLP. It also lost to NPC on the two main CIFAR banks with 1NN. The broad SOTA criterion is still unmet.

## December 16 · Relative gain in MaxHerding

In **coverherding ablation → Closer votes → MaxHerding** the [normalized disagreement weight](RELATIVE_GAIN.md) improves full-pool MaxHerding at 149/168 symmetric-noise checkpoints (+3.92 pp) with all-label 1NN. It also gains +0.81 over the matched disagreement weight. It wins only 108/168 against the three strongest references. Transferring the [same change to the ProbCover rule](CLOSER_GAP.md) lost 0.95 pp.

## December 16 · Fixed-radius disagreement on five banks

Open **coverherding ablation → Closer votes → Scorecard**. At symmetric 20–50% noise the [original disagreement rule](NOISE_TRANSFER.md) wins 239/280 against the strongest of three on 1NN, +3.55 pp. [Smoothed votes](NEIGHBOR_RADIUS.md) wins 246/280, +3.52 pp. This small difference does not justify the extra computation. Both lose to NPC on CIFAR BYOL and SimCLR, and each uses only one noise draw here. See the separate reports for the earlier five-draw check at other radii.

## December 16 · Updated radius controls

The [finer sweep](GRID.md) raised ProbCover accuracy on MoCo and ImageNet50. The same mutual neighbor orders now beat the best of three at 47/70 (+0.18 pp) on clean 1NN and 45/70 (+0.12) on clean MLP. SimCLR and Barlow Twins are the best cases. The two datasets do not show a consistent gain. Use **coverherding ablation → Five-bank comparison → Scorecard** and **Radius checks**. See also [several radii](AVERAGE.md), [vote size](SIZE.md), [self-credit](EXCLUDE.md) and [random competitors](RANDOM_COMPETITION.md).

## Earlier grid · Mutual neighbors and external controls

Use [coverherding ablation](http://127.0.0.1:18510/coverherding-ablation) → **Five-bank comparison → Scorecard → Shared votes · mutual neighbors**. The [reciprocal neighbor rule](LINKS.md) wins 62/70 at +0.49 pp on clean 1NN, against the strongest per-budget original ProbCover, full-pool U-Herding and MaxHerding. The figure falls to 38/70 at −0.05 pp after adding NPC, published U where available and [six matched Fermat controls](FERMAT.md). The original shared votes with graph agreement retain the larger mean gain on 1NN. Neither is a broad SOTA result. The [target-weight-only path tests](REACH_WEIGHT.md) underperform.

## Earlier grid · Shared votes with graph agreement

Open **coverherding ablation → Five-bank comparison → Scorecard** for the updated controls. The [transfer report](TRANSFER.md) gives the clean, synthetic, human, radius and smaller-pool results and reproduction steps. A single clean 1NN selector wins 55/70 budgets against the strongest of three references. The strongest three banks win 42/42 and CIFAR BYOL wins just 3/14. The MLP is much weaker. This is a change in acquisition affinity. The separate [incoming vote ablation](POPULARITY.md) changes only the target weight and fails to generalize.

## Earlier clean follow-up · Shared votes

In the [ablation page](http://127.0.0.1:18510/coverherding-ablation), choose **Matched radii → Scorecard**. The [shared-vote study](SPREAD.md) originally compared 14 variants at the clean-tuned parent radii with ordinary MaxHerding, both U-Herding references, both relevant ProbCover radii and NPC. On clean 1NN, Shared votes won 13/14 at +0.54 pp on CIFAR-100 SimCLR, 13/14 at +0.93 on ImageNet50 BYOL and only 3/14 at −0.67 on CIFAR-100 BYOL against the strongest including NPC. On the matched CPU MLP it won 19/42 against ProbCover (+0.12 pp). These are exploratory results with selected radii. See the linked study for the proof, exact method, per-bank CIs and results on the separate official human condition.

## Current candidate · closer only with disagreement

**Supported for symmetric synthetic noise with cosine 1NN.** The [new five-draw comparison](locked.csv) fixes the rule, first 100 and all radii, then varies the hidden training annotations. Acquisition never sees the simulated flips. Each target gets one vote per disagreeing peer among 13 neighbors. Only a candidate in its original ProbCover ball and strictly closer than its nearest labeled image can collect those votes. Remove a claimed target for the rest of the batch. The rule changes the selected examples, with an average of 920, 842 and 947 examples different from plain ProbCover at 1,400 labels across the original symmetric rates on BYOL, SimCLR and ImageNet50.

Take the higher of MaxHerding and ProbCover separately per bank, noise vector and budget. Average the five paired gains, then count strict wins over the 14 nested budgets at each of four rates. The second comparison uses [two earlier draws](closer.csv) with **both** U-Herding implementations as additional controls. Those two draws were seen during development. Each column gives wins / 56 and mean percentage points in parentheses.

| Bank | Five draws, symmetric | Five draws, asymmetric | Two earlier draws, symmetric with U | Same two, also include NPC |
|---|---:|---:|---:|---:|
| CIFAR-100 BYOL | 50 (+4.77) | 37 (+1.02) | 51 (+4.48) | 0 (−6.30) |
| CIFAR-100 SimCLR | 52 (+2.51) | 40 (+0.62) | 51 (+2.33) | 3 (−6.23) |
| ImageNet50 BYOL | 49 (+5.66) | 33 (+1.36) | 48 (+3.49) | 48 (+3.36) |

The five symmetric draw averages ranged from +3.87 to +5.06 pp. Each bank and rate won at least 12/14. Using 0.60 and 0.65 for the BYOL ProbCover reference gave 50/56 (+4.25 pp). ImageNet50 radius 0.85 was chosen on the clean test set, so this remains exploratory. The same images recur across budgets and draws. The 168 entries are descriptive comparisons, not independent trials. The two extra U-Herding controls for the five draws require new acquisitions. Only report those once measured. The five-draw table contains no NPC scores.

**Limitations.** With 50% asymmetric noise the mean gains were negative on all three banks. Clean 1NN won 4/42 against the original three references. On the original symmetric settings at 400, 800 and 1,400 the paired CPU MLP won 1/36 (−2.58 pp) against ProbCover. The fixed human CIFAR-100N condition won 25/28 (+1.75 pp) with 1NN against the three. The separate full human classifier panel tests the *discounted* closer rule. It won 23/28 against ProbCover on the CPU MLP, 17/28 against the best including both U versions and 3/28 including NPC. See [candidate checks](cpu_pairs.csv), [complete human CPU scores](human_cpu.csv) and [original 1NN](paired_1400.csv). No broad SOTA or novelty claim.

**Reproduction.** Run fresh.py --closer using the archived noise draw inputs. Run unseen.py --closer for each bank and then unseen.py --closer report. The five draws have IDs 2026121511–2026121515. Use component.py to compare exact changes. The fixed human vector is tested separately and cannot count as five samples. Run controls/prepare.py locally and stage the verified synthetic inputs from the temporary directory under cov_closer_u_20261215/inputs on Phoenix. The human inputs are already pinned on the server. Run controls/submit.sh once there, controls/sync.sh locally and refresh the dashboard. The controls run the original U-Herding drivers and retain both local and global indices. The [NPC experiment](npc/PROTOCOL.md) changes a single vote after AUM rejection. Its linear classifier and 1NN protocol are distinct.

The expanded search includes 94 alternative weights or eligibility checks, with different pilot scopes. The archive covers 36,100 candidate checkpoints. The subsequent [six coverage stability checks](STABILITY.md) and [three agreement rules](AGREEMENT.md) are separate exploratory tests. See [why the closer test matters](CLOSER.md). Existing saved results are kept intact. The methods below describe earlier stages.

## Additional checks

The [error breakdown](MECHANISM.md) reproduces all predictions for the five draws. It explains how the lead method reduces exposure to incorrect training annotations under symmetric noise. The [rank](RANK.md), [boundary](BOUNDARY.md), [predicted change](SWITCH.md), [provisional prototype](OWNERS.md) and [coverage](REACH.md) tests and their negative results are available on the ablation page. The strongest individual clean result in the new group was predicted change with local provisional features on ImageNet50, 13/14 wins (+0.99 pp) with 1NN against the pointwise best of all five references. The same rule lost on both CIFAR banks. There is no consistent clean winner.

The human panel now includes both closer-only discounted disagreement and raw predicted change plus coverage. The latter won 24/28 CPU MLP comparisons against ProbCover but only 3/28 against the strongest panel including NPC. The MLP comparison uses the same 300-epoch CPU implementation for each selection. Never compare the CPU panel with a GPU curve for a different arm.

Use replay.py for the expanded original condition list. Run fresh.py --owners and fresh.py --reach after generating the pilot orders. Run unseen.py --switch and unseen.py --reach for the later draws, followed by each command with report. Use local_check.py for CPU runs and human_controls.py report after both human candidates and the controls finish. Rebuild the selection archive with orders.py and recompute the post-selection breakdown with mechanism.py. Use collect.py and compare.py for the raw and paired tables. Run the tests in the study and the dashboard. No raw embeddings or annotation arrays are shipped.

## Earlier candidate · diminishing disagreement

**Diminishing disagreement is a candidate for acquisition under noisy labels when evaluation uses every label and cosine 1NN.** The results do not support an overall SOTA claim. Netta's AUM-retained NPC remains stronger on both CIFAR-100 feature banks. The gains do not transfer reliably to the MLP or to clean labels.

For each target $j$ let $a_j$ be the closest labeled class, $d_j$ the number of its 13 nearest training peers whose predicted class differs from $a_j$, and $n_j$ the number of labeled images inside its ball. Each prediction uses the closest normalized mean of currently observed unit features per class. A labeled target gets no vote. All others get $d_j/(1+n_j)$, even if an existing ball covers them. Within a batch the first center to cover a target receives its entire vote. Other candidates then receive nothing from that target. The first 100 images match ProbCover exactly. A separate ablation uses $d_j$ with no discount. No relabeling, oracle check or test feature enters selection.

Each row below uses 100–1,400 labels in increments of 100. The two archived draws share the original train/test split and synthetic noise rates of 20/30/40/50%. Within each draw take the strongest of MaxHerding, classifier U-Herding on the full pool and ProbCover at the same budget. Average the two paired differences before counting wins. One first-batch tie per rate is common. Results below show wins / 56 and mean gain in percentage points.

| Bank | Against the three | Also including authors’ U-Herding | Against NPC alone |
|---|---:|---:|---:|
| CIFAR-100 BYOL | 51 (+4.00) | 51 (+3.99) | 2 (−6.78) |
| CIFAR-100 SimCLR | 51 (+2.25) | 51 (+2.25) | 7 (−6.21) |
| ImageNet50 BYOL | 50 (+4.25) | 46 (+2.58) | 56 (+16.37) |

See [the exact counts](discount.csv). The denominator is 56 throughout. **This is a follow-up** to the original [all-target disagreement check](confirmation.csv). These draws had already been inspected for those other variants. For the undamped version 153/168 gains were positive (+3.13 pp). The corresponding discounted result is 152/168 (+3.50 pp). The large NPC deficit on ImageNet50 is affected by severe rejection in the original BYOL run. The ImageNet50 radius 0.85 was selected on clean test data. NPC retains its original 0.65 throughout, so its comparison is contextual.

Including both U-Herding implementations gives **148/168 (+2.94 pp)**. Including NPC as well gives **48/168 (−3.55 pp)**. The [matched CPU MLP checks](cpu_pairs.csv) compare against plain ProbCover at 400, 800 and 1,400 labels. Under symmetric noise the diminishing disagreement rule won **5/36 (−1.30 pp)**. The undiscounted rule won 2/36 (−4.82 pp). Direct reopening with diminishing votes reached 22/36 (+0.25 pp), a small gain requiring more evidence.

A further [test on three unused draws](unseen.csv) compares the single fixed discounted formula with its matched parent, ProbCover. Each entry is the number of positive mean gains over three noise draws, followed by mean gain in percentage points. MaxHerding is also available in the file. There are no matching U-Herding or NPC acquisitions for these three draws.

| Bank | Symmetric, 56 pairs | Asymmetric, 56 pairs |
|---|---:|---:|
| CIFAR-100 BYOL | 49 (+4.38) | 36 (+0.65) |
| CIFAR-100 SimCLR | 52 (+3.08) | 39 (+0.22) |
| ImageNet50 BYOL | 52 (+8.17) | 49 (+4.27) |

The 50% asymmetric case on SimCLR won once, tied once and lost 12 times against ProbCover (−1.59 pp). The main [seed-zero table](paired_1400.csv) also includes negative clean results (3/42, −1.26 pp against the three) and official fixed human labels (25/28, +1.63 pp against the three). Never pool human labels with simulated noise. At 1,400 labels the weighted rule changes on average 806, 742 and 831 selected images for symmetric noise on BYOL, SimCLR and ImageNet50 respectively. The 14 nested budgets are not independent data points.

**What was held fixed.** [ProbCover](https://arxiv.org/abs/2205.11320) and [MaxHerding](https://arxiv.org/abs/2407.12212) are the parent acquisition rules. The study checks both full-pool and authors’ [U-Herding](https://arxiv.org/abs/2412.20644), and uses [NPC](https://arxiv.org/abs/2504.04506) with each budget's actual retained labels. The two main plots compare a common 300-epoch MLP and raw cosine 1NN. The published NPC linear readout is separate. Each bank uses the original label order, seed-zero acquisition and clean test targets. The exploratory filter check in peer.csv is separate. It holds the selection fixed and varies the retained subset. These are prototype and disagreement heuristics inspired by known coverage objectives. No priority or novelty claim follows from a literature search alone.

## Verification and reproduction

* [Frozen comparisons](CONFIRMATION.md), [100–2,000 scorecard](paired_2000.csv), [primary acquisitions](accuracy.csv), [two-draw scores](discount_scores.csv), [new-draw scores](unseen_scores.csv) and [CPU pairs](cpu_pairs.csv) contain the numbers. Ordered eligible-pool indices are in selected_indices.npz with SHA-256 receipts in order_keys.csv. No raw feature bank or private label vector is committed.
* Reuse the validated lab caches in selection_pilot_20261212, classifier_grid_20261212/ablations and the sparse parent caches listed in max_weight.py. The input audit verifies each complete clean CIFAR-100 vector and the pinned human fine-label vector before subsetting. Radius 0.65 is fixed for both CIFAR-100 banks. The ImageNet50 0.85 graph is independently hash-checked.
* Run test_weight.py and reproduce the original grid with replay.py. The exact integer update subtracts each newly covered target's weight from every neighboring candidate. It checks the entire unit order. Validation labels only served model development. The persisted original test scores are exploratory. The pilot includes 38 weights and 9,980 measured budget points. Candidate sets and original controls have matching annotation hashes, labeled membership fingerprints and cold starts. The separate label-filtering ablation uses peer_check.py.
* fresh_inputs.py prints a manifest into the temporary cache. Pull the named annotation vectors, 1NN reference histories and fitted AUM masks from the same pinned Phoenix project root. Run fresh.py and then fresh.py --discount. Run unseen.py and unseen.py report using the original laboratory noise generator and verified superclass groups. It replays the entire original synthetic noise panel before generating new draws. Fixed CIFAR-100N is rerun once per applicable experiment and checked for identical membership.
* The CPU comparison uses the pinned unmodified training routine on both selections. Use local_check.py for each bank, the original validation indices, and 400/800/1,400-label budgets. Use plan.py to write the five task lists. For Phoenix, stage train.py, export_live.py, job.sh, submit.sh, the task manifests, archive_native.csv and the selected order files under cov_weight_20261215. The scripts check full-bank annotation provenance again. Each submit.sh invocation records an array ID and refuses to replace an existing receipt. Published U continues saved histories at 1,400 on SimCLR and ImageNet50 and checks each earlier membership. The new Barlow Twins and MoCo controls run from zero. The local dashboard checks for new results using the existing SSH socket while open. Use sync.sh for a manual archival pull.

## Live controls

Open the ablation scorecard with cosine 1NN. For synthetic noise it shows the average gain and the range across five paired draws at each budget. While the app is open with a connected Phoenix SSH socket, the scorecard also checks the new U-Herding runs every five minutes. It only accepts complete 14-budget orders on the expected noise hash. Only a full comparison for both U implementations across all five draws can add a synthetic rate to the extra table. Human measurements are fixed. A missing, damaged or changed partial download leaves the last verified table on screen. No dashboard action submits a job.
