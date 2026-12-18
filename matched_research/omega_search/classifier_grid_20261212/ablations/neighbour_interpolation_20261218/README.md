# Local and Global interpolation, 18 December 2026

This study changes inference only. It compares classifiers on the exact 100–2,000 label prefixes
from the main ablation. All candidates use the same observed images and labels within a cell.
The primary input banks are CIFAR-100 BYOL, CIFAR-100 SimCLR and ImageNet50 BYOL.
The annotation conditions are clean and 20%, 30%, 40% and 50% symmetric noise. The fixed
CIFAR-100N human vector is reported separately for both CIFAR banks. D uses only clean
and the paired CIFAR-100N control.

## Prespecified grid

Keep all unit normalizations, use the original eigenvalue floor and exclude unseen classes.
Local uses the covariance of the residual to the mean of the nearest k other eligible images.
Global uses the covariance of the eligible features. Each transforms centered features by the
negative power α of the covariance shrunk by λ toward its mean eigenvalue times the identity.
The Global score fraction is B/(B+βC), with B labels and C possible classes.

| Family | Settings | Changes |
|---|---:|---|
| A | 15 | Local triples (k, λ, α) of (13, .75, 1.25), (50, .5, .75), (100, .5, .75). Cross each with β of 30, 45, 60, 90, 120. Global α stays .4. |
| B | 36 | Local alone with k of 25, 50, 75, λ of .5, .625, .75 and α of .75, 1, 1.125, 1.25. |
| C | 60 | For each A setting vary only Global α over .30, .325, .35 and .375. |
| D | 63 | For each of the three Local settings use ρ of .0025, .005 and .01. Evaluate standalone Local and the β=30 and 60 blends, adjusting Local only, Global only or both. |

D scores a class with the transformed query dotted into `(I + ρ p D_c)^(-1) u_c`, where p is
feature dimension and D_c is the covariance of its transformed labeled examples divided by
the class count (population convention). The adjusted prototype is left unnormalized. A singleton
keeps its unit prototype. Use each head's own geometry, then combine the scores.

Of 174 settings, six reuse exact archived primary counts. The two repeats reuse the available
subset and calculate the remaining points. Six additional original and component controls are
computed independently and compared to archived counts where available. Do not rank controls
as new methods. The guarantee is matched classifier comparisons on the same label histories.
ProbCover radii and the idea to blend were informed by past test results. Results on these
benchmarks remain exploratory.

## Selection and execution

Only validation images enter the first stage. Average the ten Random draws first. Give Random,
MaxHerding and ProbCover equal weight. Average the 20 budgets and three banks equally.
For noisy selection average the four symmetric rates. Use the mean of clean and symmetric
validation accuracy as the primary criterion. Save the common, per-regime and per-family
choices with lexicographic tie breaking. D is eligible for the clean choice only. CIFAR-100N
has no effect on selection. Nested budgets and repeated test images are correlated.

The local pins.py extracts equivalent prior counts into separate files for validation and each
test draw. order_pins.csv is the earlier order audit. The Phoenix directory uses the same name
as this directory, alongside neighbour_10000_20261215 and neighbour_ablation_20261215.
Run `SLURM_SUBMIT_DIR="$PWD" bash worker.sh check` before `bash launch.sh`.
The first submitted validation array is 33016781, the validation lock is 33016782, and the
dependent test array is 33016783. Test indices 0–2 use the original histories, 3–5 and 6–8
use the two repeats. The test runner verifies locked.json before loading test examples.
Output files in counts/{validation,test0,test1,test2} contain correct counts indexed by
selection, condition and budget, with denominators, protocol and order digests. Cases follow
design.CASES with the inapplicable conditions removed. Clean and human annotations remain
fixed across repeats. Repeats change the ten Random selections and the symmetric label draws.
