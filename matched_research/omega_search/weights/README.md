# Bootstrap instability as a MaxHerding weight

## Acquisition

Start with the original MaxHerding bank of 45,000 unit BYOL embeddings, an empty acquired set `L`, and batches of 100. Each purchase reveals exactly one observed annotation. For a target image `j` and candidate `i`, let `K(j,i) = exp(−||z_j−z_i||²)`. At the start of each batch, compute target weights. Within the batch do the following 100 times, keeping weights fixed.

1. For each target compute its current coverage `c_j = max(K(j,l) for l in L or already selected in this batch)`, or zero if empty.
2. Select the unacquired `i` with the largest `Σ_j ω_j max(0, K(j,i) − c_j)`. Resolve ties by the original ascending eligible row ID. Update coverage immediately.
3. At batch end read the 100 selected annotations. Evaluate the unchanged reference classifier and cosine 1NN on all 10,000 clean test images.

**One change.** MaxHerding sets `ω_j = 1` for all targets. The proposed weight is `ω_j = 1 + u_j`. For the first batch all weights are one in every arm. To get `u_j` from `m ≥ 2` acquired annotations, sort acquired images by descending similarity to `j`. Call their observed labels `y₁,…,yₘ`. Ties follow acquisition order. Imagine sampling `m` anchors with replacement, conditioned on never choosing the single nearest anchor. For each backup rank `r = 1,…,m−1` compute

```
b_r = ((m−r)/(m−1))^m − ((m−r−1)/(m−1))^m
u_j = Σ_r b_r · 1[y_(r+1) ≠ y₁]
```

`b_r` is the probability that backup rank `r` is the nearest surviving anchor. For example with three annotations `A,B,A`, the two backup probabilities are `7/8,1/8`. The predicted label flips in `7/8` of those resamples, so `ω = 1.875`. The single-backup ablation replaces `u_j` by `1[y₂ ≠ y₁]`. For fixed nonnegative weights, each improvement is exactly the marginal gain of weighted maximum coverage. Recomputing weights between rounds changes this objective between rounds.

Unconditional bootstrap disagreement equals `((m−1)/m)^m · u_j` because retaining the first anchor guarantees the same prediction. The ranking is consequently identical to ordinary bagged-nearest-neighbor vote disagreement at a fixed label budget. Bagged nearest-neighbor and its analytic rank weights have prior art. This experiment tests the particular instability weight inside the laboratory's MaxHerding acquisition. [Hall and Samworth](https://academic.oup.com/jrsssb/article-abstract/67/3/363/7109474)

## Three evaluations

- **Full acquisition** uses the pinned native source `2659c225dd223bdfc623b6d88c1ac993e0316a27`. The adapter in `run.py` replaces only its weight callback. The 45k pool, original greedy code, first 100 queries, frozen feature bank, known corruption draws, classifier, train/validation split and all 20 checkpoints stay paired. Compare to archived unit MaxHerding, lab calibrated-margin U-Herding and graph-JS. The U-Herding comparison uses the lab's fixed bandwidth. Slurm array `32712741` writes to `/cs/labs/daphna/tomn/projects/cifar100_omega_bootstrap_20261129`. It covers clean, symmetric and asymmetric 20/30/50%, and separately the actual fixed human CIFAR-100N labels. The archive has one split/draw per condition. Score classification accuracy at 400/800/1200/1600/2000 and report all intermediate budgets as secondary. [U-Herding paper](https://arxiv.org/abs/2412.20644)
- **Reduced-pool acquisition** independently runs all 20 budget checkpoints on three fixed random 5k subsets of the 45k eligible train rows. Sorted row IDs are drawn without replacement using NumPy RNG seeds 20261129, 20261130, 20261201. Every arm uses the native greedy selector with the same unit-feature RBF computed locally and the same 10,000-image clean cosine-1NN test. `pilot.csv`, `pilot_20261130.csv` and `pilot_20261201.csv` hold raw percent accuracies. These are pool replications, sharing the underlying label vector and test set. Only the full study measures classifier accuracy and the 45k population.
- **Error detection** in `diagnostic.csv` shares one frozen archived MaxHerding acquisition history across all scores. The 100% clean 10k test split appears only in evaluation. For each condition and budget, a test image is an error if its nearest acquired image's observed label differs from its true label. AUROC counts ties as half; the top-decile precision is the expected fraction of real errors among 1,000 flagged images, breaking score ties uniformly. Compared scores include first backup, 1NN distance, first-to-second distance ratio, nearest rival-class distance ratio, local disagreement on five/ten nearest anchors, and Trust Score. The ten-point control is the released kNN-confidence method. The default released Trust Score uses no filtering and the second-nearest anchor *within each class*. Its negative predicts error. For the nine cells containing an absent or singleton class, `trust_sparse_extension` explicitly assigns infinite second-nearest distance to that class. `trust_released` contains only defined cells. [Jiang et al., NeurIPS 2018](https://papers.nips.cc/paper/7798-to-trust-or-not-to-trust-a-classifier) · [Released implementation](https://github.com/google/TrustScore/blob/master/trustscore/trustscore.py)

## Reproduction

Prepare a directory `archive` containing the original study's `inputs/{eligible,*_observed}.npy`, `trajectories/clean_maxherding/selected_indices.npy`, plus `geometry.py` copied from `source/deep_al/vast_noisy/js_ablation20261102`. `bank` holds the four NumPy train/test feature/target arrays. `human` contains the official clean and human label vectors, prepared by `matched_research/human_grid/prepare_labels.py`. Both programs verify the 50k clean vector before using subset indices. The real human noise vector has 20,100 disagreements. Feature files are unchanged. `input_hashes.json` records SHA256 of the local inputs used.

```
python pilot.py diagnostic bank archive human diagnostic.csv
python pilot.py pilot bank archive human pilot.csv --pool-seed 20261129
```

For a full run, copy `run.py`, `weights.py` and `launch.sh` into the new isolated cluster directory. From the immutable archived checkout run the launch script once with `prepare`, then submit `sbatch --array=0-15%8 launch.sh`. The initializer expects a fresh output folder.

## Reduced-pool results

Each row averages 15 paired comparisons (three eligible pools × five primary checkpoints). Accuracies and differences are in percentage points. The single-backup column subtracts the paired accuracy of the one-neighbor ablation from bootstrap accuracy.

| Training condition | MaxHerding 1NN | Bootstrap 1NN | Δ vs MaxHerding | Δ vs single backup | Wins vs MaxHerding |
|---|---:|---:|---:|---:|---:|
| Clean | 49.49 | 49.03 | −0.47 | −0.18 | 3/15 |
| Symmetric 20% | 37.96 | 38.81 | +0.85 | +0.10 | 15/15 |
| Symmetric 30% | 33.26 | 33.96 | +0.70 | −0.04 | 14/15 |
| Symmetric 50% | 23.62 | 24.11 | +0.49 | +0.14 | 14/15 |
| Asymmetric 20% | 39.78 | 40.21 | +0.43 | +0.00 | 13/15 |
| Asymmetric 30% | 35.27 | 35.65 | +0.38 | −0.08 | 13/15 |
| Asymmetric 50% | 26.18 | 25.81 | −0.37 | −0.13 | 4/15 |
| CIFAR-100N human | 37.45 | 37.78 | +0.33 | +0.08 | 13/15 |

The diagnostic across 40 fixed-history cells yields 0.841 mean error AUROC and 94.15% mean top-decile precision; k=10 neighbor disagreement yields 0.828 and 90.42%. In the 31 cells with at least two acquisitions per class, bootstrap yields 0.855 and 95.68%; released default Trust Score yields 0.845 and 92.62%. These compare scores on held-out images. The measured reduced-pool acquisition gain averages +0.29 points over MaxHerding and −0.01 against single backup across all 120 cells.

`forks.py` separately tests eight full-45k-pool one-batch interventions (Slurm array `32712966`, maximum two concurrent CPU tasks). At each 400/800/1200/1600 prefix of the official MaxHerding history, take its archived next 100 purchases as the reference, or let each alternate omega choose its own next 100 from the same starting prefix using the original greedy coverage kernel. All three arms evaluate the purchased noisy labels with the original cosine 1NN on 10,000 clean test examples. Each artifact saves the 100 new row indices. Forks restart from the shared archive at every budget.

## Separate label-free weight

Assign each pool image `x` to its nearest acquired anchor `a(x)` and let `p_a` be the fraction assigned to anchor `a`. A second one-component experiment sets `ω_x = p_a(x)` in the same MaxHerding gain, with unit weights in the empty first round. The probability two randomly drawn pool images share the same annotated anchor is `C = Σ_a p_a²`. If each anchor suffers an independent error with common variance `v`, the variance of their mass-weighted error fraction is `v C`. The derivative of `C` with respect to anchor mass is `2p_a`, motivating extra coverage in heavily shared cells. Actual greedy selection uses the frozen weighted kernel gain and only recomputes the assignments after each batch. This variance argument is a surrogate, not a bound on expected classification accuracy. Voronoi-based active selection has prior art. [Cho et al., TESSAR](https://proceedings.iclr.cc/paper_files/paper/2026/hash/5182c449a0ee28ec46356e4248c1a6d2-Abstract-Conference.html)

`concentration.py` runs independent selection histories for this rule and MaxHerding. Acquisition reads only geometry, so each history serves every annotation condition. `concentration.csv` records the paired 1NN accuracy, `C` and acquisition-order hash on the same three 5k pools as above. Relative to MaxHerding, the rule cut `C` by 6%, 4%, 14%, 22% and 27% at 400, 800, 1200, 1600 and 2000 labels. Mean accuracy changes were +0.49 points clean, +0.96/+0.79/+0.44 symmetric 20/30/50%, +0.23/+0.29/+0.11 asymmetric 20/30/50%, and −0.02 on human labels. Overall gain was +0.41 points, 79 wins in 120 paired cells. The full GPU grid concerns the bootstrap study only.

`check_trust.py` independently executed the authors’ unmodified `TrustScore().fit/get_score` with scikit-learn 1.7.2 on all 10,000 test images for every supported cell. `trust_release.csv` contains the 31 results. All 31 top-decile precisions match the vectorized computation exactly. The largest absolute AUROC difference is 0.000000254. For a full-pool fork export, call `python collect_forks.py path/to/forks output.csv`; a complete study has 96 rows.

All 96 full-pool fork rows are available in `full_forks.csv`. Over the 32 condition-by-start pairs, `1+u` averaged +0.121 points against buying the official next 100 MaxHerding labels (23 wins) and +0.023 against single-backup weighting (18 wins). Its mean effects versus MaxHerding were −0.14 clean, +0.17/+0.37/+0.42 symmetric 20/30/50%, +0.08/+0.16/−0.26 asymmetric 20/30/50%, and +0.16 on human labels. Each comparison starts from the same already acquired history and evaluates a fresh batch of 100; complete 2,000-label trajectories answer a separate question.
