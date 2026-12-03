# Weight recurring disagreements less

With 1NN, the raw vote discount beat all three herding controls at every clean and symmetric budget, but at only 9/17 and 7/17 of the asymmetric 40% and 50% budgets. Hard support beat them in 17/17 asymmetric 50% cells. A diagnostic that used only purchased labels estimated how often two disagreements involving the same observed class named the same rival. At 2,000 purchases its value was 0.50 for asymmetric 50%, 0.04 for symmetric 50%, 0.32 for clean and 0.21 for human annotations on the vote-based trajectories. Even on a single shared hard-support purchase list the two 50% settings separated (0.37 versus 0.04). This is an observed property of these purchases. The statistic need not identify noise type or distinguish annotation errors from true class boundaries.

Before measuring new trajectories we specified one change. At the start of a batch find all pairs of bought images whose radius neighborhoods overlap. Each distinct pair with disagreeing labels a,b contributes once to the count H_ab and once to H_ba. For class a let T_a be its total number of disagreements. Among classes with T_a at least two, first choose a class proportionally to T_a, then sample two distinct disagreements involving that class. Let g be the probability that they name the same rival. Thus

    g = sum_a [sum_b H_ab (H_ab−1) / (T_a−1)] / sum_a T_a

over those classes. Set g to zero when none qualify. Define the new MaxHerding target weight by

    omega_j = g * hard_support_j + (1−g) * vote_discount_support_j.

The hard and vote-based scores are computed on the **same method's current acquisitions**, using the [original formulas](../support/PROTOCOL.md). An unvisited radius neighborhood retains full demand. Extra votes in an already visited neighborhood lose more weight when the same rival repeatedly appears. Freeze g and omega during the batch. Compare to a fixed g=1/2 control to isolate the adaptive coefficient. The endpoints g=0 and g=1 recover the two previously tested rules. Only purchased observations enter the score. No noise setting supplied by the experiment is used to select the rule.

The first readout is cosine 1NN at all twenty checkpoints of all ten settings. The 300-epoch MLP remains the primary study endpoint. The prospective reason to promote this ablation is a mean gain of at least 0.5 points and a majority of pairwise wins over raw vote discount at each of asymmetric 40% and 50%, while retaining positive average gains over all three herding references on clean, human and pooled symmetric noise. Report a miss even if the method wins isolated cells. The original-goal 14/17 thresholds still apply to broad claims.
