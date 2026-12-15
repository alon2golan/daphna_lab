# Would changing the nearest label help or hurt?

The closer-disagreement rule gives every candidate the benefit of the doubt. Even an image predicted to carry the same wrong label gets all the votes when it moves closer. Replace the vote with the predicted change in correct decisions, including potential harm. Freeze the following test before scoring any new order.

For each observed class use the unit sum of its labeled training features. For all training images predict the closest class. For each target j, count the 13 nearest other training images by predicted class, giving v_j(c). Let a_j denote the label of its current closest representative. Use the observed label for earlier rounds and the provisional prediction for an image chosen during this batch. For a candidate i, only targets inside its usual ProbCover ball and strictly closer to i than their current representative can change. On those targets use v_j(p_i) − v_j(a_j). The coverage arm adds 13 if no labeled or pending image covers j. Each target contributes an integer between −13 and 13 before this bonus.

Take the candidate with the largest sum, breaking ties by pool position. Update every affected target immediately, even if this reduces a score. A second closer candidate may replace the first. Each step is the exact change of the proxy objective, the sum of neighborhood votes for each target's current representative plus an optional 13 per covered target. Proxy predictions are fixed within a batch. Reveal only the selected 100 ordinary labels per batch. Keep them all. The cold start is exactly ProbCover. No ground truth is available for pending images.

Primary raw prototypes, paired with and without the unit coverage term. Secondary use the fixed local transformed prototype features for both variants. The radius graph, nearest label and 13 neighbors always use original features. Screen on clean and fixed human CIFAR-100N, plus symmetric 40% and asymmetric 50% on all three banks. Compare against the previous closest-only disagreement rule, original ProbCover, the strongest of three and the full reference set. Retain all outcomes, using the same clean 1NN criteria and historical radii as RANK.md.

## Follow-up

The original pilot showed +0.99 pp clean on ImageNet50 with local prototypes and no coverage term, but −2.77 on BYOL and −1.77 on SimCLR. For the raw rule without coverage the asymmetric 50% gains were +1.32, −2.04 and +2.97 on BYOL, SimCLR and ImageNet50. Reuse the five earlier annotation draws, clearly exploratory, on all four asymmetric levels to check whether this transfers. Use the simple raw version without any bonus and the same fixed human labels. For the original annotation grid expand raw, raw plus coverage, and local across all conditions. Independently check raw with coverage on both the original clean and symmetric 40% and fixed human labels, using the original 300-epoch CPU comparison against ProbCover. No changes depending on the data bank.

### Additional CPU panel

The raw score with coverage improved the original clean MLP only 5/9 times (+0.23 pp), but symmetric 40% was 6/9 and the fixed human data were 6/6. Expand to all original symmetric levels on the same three budgets, and all 14 budgets under fixed human labels with both U-Herding versions, MaxHerding, ProbCover and NPC. The first three human budgets have informed this expansion. Keep these comparisons separate.

## Results

The five asymmetric draws did not reproduce the encouraging high-noise results. Against the stronger of MaxHerding and ProbCover at every draw and budget the raw rule won 30/42 at 20%, 25/42 at 30%, 6/42 at 40% and 0/42 at 50% (−2.18 pp). The raw rule with coverage improved the MLP at 16/36 symmetric checkpoints (+0.09 pp average) on the original draw. The same rule on human labels won 24/28 vs ProbCover (+1.31 pp), 16/28 vs the strongest of PC, MaxHerding and both U-Herding implementations (+0.38 pp) and 3/28 when including NPC (−1.41 pp). Human classifier comparisons use identical original 300-epoch CPU training for each arm.

The local version without coverage won 13/14 on clean ImageNet50 (+0.99 pp) against the strongest of all five references in 1NN, including the authors' U-Herding. Its CPU MLP gain over ProbCover alone at 400, 800 and 1,400 labels was +1.72, −0.08 and +0.76 pp. The corresponding CPU comparison on both clean CIFAR-100 banks lost all six checkpoints. The selected targets and evaluation differ strongly by bank. There is no cross-bank clean winner.
