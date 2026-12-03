# Radius degree in Gaussian MaxHerding

**Question.** Does emphasizing well-supported locations improve representation quality in the standard MaxHerding loop? For unit BYOL features, let

    d_j = 1 + Σ_{k ≠ j} 1[||z_j - z_k||₂ < 0.65].

The primary arm sets the target weight to its neighborhood size, ω_j = d_j. The paired ablation uses ω_j = √d_j to reduce the influence of the densest locations. Plain MaxHerding uses ω_j = 1. All arms share the original first 100 Gaussian MaxHerding purchases with uniform weights. For the remaining batches the procedure is

1. Read the published ProbCover radius graph on the 45,000 eligible BYOL vectors, before acquiring labels. Count each other neighbor once per target. Each isolated target receives weight one under both rules.
2. Set c_j to the greatest Gaussian similarity of target j to any previously chosen image. For each available candidate i calculate Σ_j ω_j max(0, exp(−||z_i−z_j||₂²)−c_j).
3. Select the largest score using the native greedy tie order, update coverage and repeat until the batch contains 100 images. Repeat through 2,000 purchases. The density scores stay fixed throughout. One ordered list per arm applies under all annotation conditions.
4. Reveal each purchased image’s observed annotation once. At each checkpoint fit the original all-label 300-epoch neural classifier and evaluate cosine 1NN on the same purchases. Both predict the 10,000 original clean test labels. The fixed split has 45,000 eligible training examples and 5,000 held out for the native classifier.

The identity behind raw degree weighting is Σ_j d_j gain_j = Σ_{(j,k) in radius graph} gain_j, including one self edge per vertex. This rewards improving coverage at a target for each nearby image and gives dense regions extra influence beyond their frequency in the original sample. Square root compresses the resulting target-weight ratios. Both objectives are nonnegative weighted sums of the original marginal gains, so the standard fixed-weight coverage objective remains monotone and submodular.

**Pairing.** Dataset, first 100, original Gaussian kernel and units, budget sequence, fixed seed, stored annotation vector, classifier code, validation rule and test targets match the existing MaxHerding, lab U-Herding, base JS and 1+u rows. Plain ProbCover is a separate contextual comparison because its acquisition kernel and first batch differ. The public radius graph was computed by the original ProbCover GPU implementation using a strict distance threshold and normalized BYOL features. A stored hash guards the graph and its source. The runner checks for duplicate directed edges, a single self edge per image, identical eligible row order, sparse-cache RBF hash and original first-batch order. For each new weight, it replays the second batch using the original dense selector and compares all 100 IDs and marginal gains against the accelerated computation. No queried or evaluation label enters the new score.

**Setting.** Clean CIFAR-100, human CIFAR-100N, and symmetric/asymmetric 20/30/40/50%, separately. The runner validates the official full human fine-label vector and its matching clean labels against the feature bank before querying any subset. Report the twenty 100–2,000 checkpoints and paired gain for each of the seventeen 400–2,000 budgets.

**Cluster layout.** Stage density.py, run.sh, ../../sparse/selector.py and ../../snapshot_io.py in /cs/labs/daphna/tomn/projects/cifar100_radius_degree_20261203. With the existing pinned project directories, run bash run.sh prepare. Run bash run.sh acquire 0 and bash run.sh acquire 1. When the two ordered histories exist, run bash run.sh fit INDEX for indices 0–19 on the original GPU environment. Finally run bash run.sh collect. The density arrays are degree.npy in local eligible-row order, and radius_degree.npz and sqrt_radius_degree.npz contain local and full-bank ordered purchase IDs. The verified export is accuracy.csv. Original launch IDs were 32754094, 32754095 and 32754097.

### What the weights emphasize

On the original radius graph, the median eligible image had degree 4, one quarter had degree 1 and the largest degree was 219. Of the 45,000 images, 15,281 had no other image within the radius. The mean degree of the images *selected* at 2,000 purchases was 78.89 with raw degree, 50.25 with square root, 27.12 with plain MaxHerding and 26.43 with plain ProbCover. Of the original 2,000 MaxHerding purchases, 585 appeared in the raw degree arm and 1,013 in the square-root arm.

The two new histories also have a fast cosine 1NN replay. Run bash run.sh nearest INDEX for indices 0 and 1 on a CPU node. Each computes the nearest row on all 10,000 test images at every budget and pairs it with each original annotation vector. The verified memberships allow comparison with each native GPU 1NN checkpoint. Slurm job 32754123 executed this replay. The GPU fit indices 4–18 from 32754097 exited on the initial hosts before opening their logs, and only those indices were resubmitted in 32754178.

### Original-grid results

Paired mean gain in percentage points across every 100-label checkpoint from 400 to 2,000 and ten settings, with strict wins out of 170:

| Candidate | Reference | Native MLP | Cosine 1NN |
|---|---|---:|---:|
| Degree | MaxHerding | −2.007 (27) | +0.154 (98) |
| Square root | MaxHerding | +0.431 (96) | +0.548 (123) |
| Square root | U-Herding, fixed bandwidth | −0.002 (82) | +0.549 (116) |
| Square root | Original 1+u | +0.052 (77) | +0.085 (91) |
| Square root | Base JS | +0.417 (104) | +0.627 (137) |
| Square root | Plain ProbCover (context) | −1.176 (27) | −3.460 (0) |

Against MaxHerding, square root’s neural mean over the ten settings decayed from +2.95 points at 400 to +1.18 at 800, +0.01 at 1,200, −0.45 at 1,600 and −0.87 at 2,000. At the 17 checkpoints it averaged +1.77 neural points under symmetric 40% and +1.92 under symmetric 50%, versus +0.19 with human labels. Raw degree emphasized dense neighborhoods too strongly for the full native readout. Square root improved over raw degree by 2.438 neural points (167/170 wins).

### Error profile after selection

The diagnostic counts training images within radius 0.65 of each test image, using unlabeled features. Of the 10,000 test images, 4,770 had zero neighbors, 1,562 had 1–3, 1,747 had 4–23 and 1,921 had at least 24. Each table entry is the average within-bin accuracy difference in points (square root minus Max), pooled over the ten conditions and each checkpoint in the stated window. Test labels enter only when scoring stored predictions; both arms use the same bin assignments.

| Readout and budget | Zero neighbors | 1–3 | 4–23 | 24+ | All images |
|---|---:|---:|---:|---:|---:|
| MLP, 400–800 | −0.38 | −0.30 | +3.01 | +8.18 | +1.87 |
| MLP, 1,200–2,000 | −1.52 | −2.30 | +0.15 | +3.83 | −0.32 |
| 1NN, 400–800 | +0.50 | +1.08 | +2.89 | +2.84 | +1.46 |
| 1NN, 1,200–2,000 | −0.45 | +0.13 | +0.70 | +0.91 | +0.10 |

At 1,200–2,000 labels the dense test group retained a neural gain, while the two sparse groups, together 63.3% of all test images, fell below Max. The observed purchase-error fraction over nine noisy conditions averaged 31.5% vs Max’s 35.6% early, and 33.7% vs 34.8% later. This retrospective calculation uses clean training labels only to measure errors in labels acquired previously. Run profile.sh original to reproduce the saved aggregate counts in error_profile.csv and purchased.csv. The CPU radius calculation reproduces archived training degree exactly on a fixed random 256-row audit.
