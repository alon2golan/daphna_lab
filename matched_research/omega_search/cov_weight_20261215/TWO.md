# Two plausible labels

Under asymmetric pair noise, the same true class can produce two different observed classes. Suppose two labels are equally probable for a homogeneous group. Even if we select another member of that group, its expected match probability is still 1/2. Disagreements between two plausible labels alone may spend the budget without changing this expectation. Use no transition, class order, rate or noise-family information.

Freeze the following before estimating performance. Start from the identical closer-only disagreement rule. Use its current unit prototypes and neighborhood of 13, and replace top-one disagreement with the proportion of neighbors whose **two** best prototype classes both exclude the current nearest label. Ties follow class order as in the top-one method. Count each label only once. Keep all other details including first 100 and coverage eligibility. Compare three rules:

1. Two plausible = fraction excluding the current label from both top classes.
2. Two plausible with coverage = 1 when outside all previous balls and the above fraction otherwise. Pair this weight with the earlier coverage-first top-one rule as well.
3. Half credit for runner-up = mean of the original weight and the top-two version. Equivalently, give one vote if the label ranks third or worse, half if it ranks second and zero if first.

Same panels, controls and exploratory thresholds as REGION.md. Check the two earlier draws and the five held histories for leading weights, keeping fixed human labels separate. A top-two list is an estimator of plausibility, not knowledge of the true corruption process.

The CIFAR seed-zero pilot favored half credit in 40% asymmetric noise and the two-class variant in 50%. Before inspecting the five-draw alternatives, lock the comparison to these two and the region fallback on both 40% and 50% asymmetric settings, no averaging of the original seed into the repeat. Hold out a genuinely new draw if a rule passes here. These repeat draws were seen for the older rule, so they are still exploratory.

## Follow-up

The apparent advantage of two plausible labels at asymmetric 50% on the first draw disappeared. Across the five earlier noise draws, averaging the paired per-draw gain against the higher of MaxHerding and ProbCover before scoring each budget, the two-label variant won 0/42 at −1.46 pp. The half-credit and region fallback variants won 5/42 (−0.84 pp) and 2/42 (−0.92 pp). At 40% the same variants won 10/42, 27/42 and 30/42. The original disagreement rule averaged +0.61 pp at 40%, above all three alternatives. These comparisons reuse earlier noise vectors.
