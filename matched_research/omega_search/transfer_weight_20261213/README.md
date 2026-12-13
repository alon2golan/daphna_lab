# Shared Prototype Regret across acquisition methods

[Final research review](RESEARCH_REVIEW.md) · [Tuned ProbCover](RADIUS_RESULTS.md) · [Seed 3 protocol](VALIDATION.md) · [Ablation](ABLATION.md) · [Screening results](VOTE_RESULTS.md)

[Original fixed-radius pilot](RESULTS.md) · [Study design and follow-ups](PROTOCOL.md) · [Per-budget comparisons](transfer_check.csv) · [Image-set overlap](selection_overlap.csv)

The first question is whether one change helps an existing method. The second is whether a fixed selector beats every competing reference across datasets. Keep the two questions separate. The Streamlit page **4 methods 13.12 → Transfer** provides both comparisons for the same measurements. Select **Shared Prototype Regret**, **Main comparison**, **Clean**, then **Matched parent** or a reference panel. All curves use 100-label increments from 100 through 1,400. A short screen only has four points. The best-of-three panel uses the lab's full-pool, fixed-bandwidth classifier U-Herding. The next panel adds the released adaptive selector.

## Selection rule

1. Run the parent's unmodified first batch. Receive 100 labels once. Keep all of them. Use only the current training pool and this arm's observed labels to compute each later batch.
2. Let $K_{ij}$ be the parent's similarity from candidate $i$ to target $j$. ProbCover uses the radius indicator. MaxHerding uses $\exp(-\lVert z_i-z_j\rVert^2)$ on unit features. Set $C_j=\max_{l\in L}K_{lj}$. Let $N_j$ be the 13 nearest other training images to target $j$, regardless of whether they are labeled.
3. Fit the original temperature-calibrated acquisition MLP on the observed labels to get probabilities $p_j(c)$. In parallel, use the existing [training-only local transform](../prototype_regret_20261212/PROTOCOL.md) for class prototypes. With $A$ the covariance of differences from the 13-neighbor mean, use $h_i=\operatorname{unit}(A^{-1/4}(z_i-\bar z))$, flooring eigenvalues at $10^{-6}$ times their mean. Normalize the labeled vector sum per observed class. Predict the nearest class prototype for each neighbor. Let $q_j(c)$ be the fraction of these 13 predictions that choose $c$.
4. Set $R_j=\max_c q_j(c)-\sum_c p_j(c)q_j(c)$. This equals the probability that a draw from $p_j$ disagrees with a draw from $q_j$, minus the minimum disagreement with $q_j$ achievable by a constant answer. A unanimous vote gives $1-p_j(c)$ for its preferred class. Tied uniform votes give zero.
5. For each available center, an improvement to $j$ covers the thresholds in $(C_j,K_{ij}]$. Average the fraction of this mass shared with one uniformly chosen neighbor. Use zero for a target with no remaining improvement and fall back to unit sharing if the whole vector vanishes.

$$
S_j=\frac{\sum_{t\in N_j}\sum_i[\min(K_{ij},K_{it})-\max(C_j,C_t)]_+}{13\sum_i[K_{ij}-C_j]_+}.
$$

6. **Replace the unit target weight by $\omega_j=S_jR_j$**. Freeze it for this batch. Select the available candidate maximizing $\sum_j \omega_j[K_{ij}-C_j]_+$. Mark it selected and update $C_j\leftarrow\max(C_j,K_{ij})$ after every pick. After 100 picks receive the batch's ordinary annotations. Evaluate with the same original MLP as the parent. Repeat to 1,400. A separate test inside released U-Herding replaces its margin weight and preserves its sampled pool and adaptive kernel.

For binary balls $S_j$ counts how often a center newly covering $j$ also covers a neighbor. For a Gaussian kernel it measures the overlap in coverage levels. For example, intervals $(0.4,0.8]$ and $(0.6,0.9]$ overlap by $0.2$ out of $0.4$. If $S_j=0.5$, $p=(0.3,0.7)$ and the neighbors vote 10 to 3, then $R_j=4.9/13$ and $\omega_j=2.45/13$. The prototypes guide acquisition only.

## Reproduce the analysis

The local [Acquisition results · 13.12](http://127.0.0.1:18510/acquisition-results) page opens on clean data. **Mean of seeds 1–3** shows the primary comparison. **Confirmation · seed 3** also includes paired test-image intervals. Select **Mean of seeds 1–2** for the ablation or **Pilot · seed 0** for synthetic noise. Both accuracy views offer figures and a scoreboard. The **Pseudocode** view contains the full method.

For a standalone copy from this branch, run `python3 -m streamlit run vast_herding_dashboard_20261120/acquisition_review_tab.py` at the repository root. The main dashboard is in the separate existing app checkout. The [navigation patch](../../../vast_herding_dashboard_20261120/acquisition_review_navigation.patch) registers the page there.

Run the following from this directory. The checked-in CSVs and logs of membership hashes are enough for the local summaries. Python with NumPy and pandas is required. The dashboard checks additionally use Streamlit and Plotly.

```sh
python3 report.py
python3 confirm.py
python3 evidence.py
python3 promotions.py --complete
cd ../../../vast_herding_dashboard_20261120
python3 export_transfer.py
python3 export_dec13.py
python3 export_acquisition_review.py
python3 test_acquisition_review.py
python3 test_dec13_transfer.py
python3 test_dec13.py
python3 test_dec13_radius.py
cd ../matched_research/omega_search/transfer_weight_20261213
python3 research_review.py
```

For a new snapshot, run `bash sync.sh` and then `bash overlap.sh` before the analysis, with the Phoenix gateway connection active. The first command retrieves study records. The second verifies order hashes and calculates overlap counts from frozen histories. The archive name, seed and annotation hashes are part of the comparison. The application reads exported CSVs on rerun. After installing the Transfer and ProbCover radius views, export the score, transfer, radius grid and radius pair CSVs together. [Radius results](RADIUS_RESULTS.md) separate exploratory radius tuning and training-only purity selection.

## Phoenix runs

To regenerate the separate repeat-seed ID and 1NN audit, run `bash fetch_diagnostics.sh` after `confirm.py` and then `python3 selection_audit.py` with SciPy installed. This uses the private validated feature cache populated by [the feature fetcher](../selection_pilot_20261212/fetch.py). Each checkpoint verifies the ordered training indices and labels against its original MLP membership hash. The saved `selection_audit.csv` lets the dashboard regenerate without the feature cache. Seed 3 appears only after all six arms have finished in all five conditions. The unshared ablation appears in the repeated comparison only after all 18 new curves and both earlier ImageNet50 ProbCover curves are complete.

Each array has a group name, a text file of tasks in zero-based index order, and a Slurm ID saved alongside. The existing jobs are in the isolated Phoenix directory `/cs/labs/daphna/tomn/projects/transfer_weight_20261213`. Feature banks, archived source, GPU runtime and other experiment histories stay there. Launchers depend on those resources. App exports and paired comparisons can be reproduced without copying the banks.

| Groups | Purpose |
|---|---|
| validation, validu | Confirm one fixed weight on both selectors against four matched controls, with paired test-image intervals. |
| ablate | Remove the shared-coverage calculation on seeds 1 and 2. Reuse the two earlier ImageNet50 ProbCover results. |
| followmax | Repeat plain regret on MaxHerding with seed 3 after inspecting the controls. This is separate from the frozen confirmation. |
| vote, multiclass, opportunity, rivals, committee, quadratic | Screen competing uncertainty weights on frozen histories. See the [formulas](VOTE_PROTOCOL.md) and [extension audit](promotions.py). |
| extend, ambiguity | Complete earlier clean and paired human histories. Screen adjusted Gini separately. |
| recheck | Change the classifier training seed with acquisition fixed. |
| reseed | Rerun both acquisition and evaluation for seeds 1 and 2. The new-selection view requires all five arms per seed. |
| prepare, encoders | Verify baseline orders on two more CIFAR-100 feature banks and run both weighted selectors. |
| noisy, symmetric, asymmetric | Screen every synthetic rate and fill the ten remaining budgets. |
| geometryrule | Check the training-support rule at 14 budgets for three seeds. |
| fullpair, firstextra, ballextra | Complete the selected trajectories without acquiring labels again. |
| pairweight | Change the adjusted Gini weight by the excess pair mass or a square root. |
| radiusmlp | Evaluate all remaining plain ProbCover orders with the original classifier. |
| sameball | Complete two weighted methods on the radius chosen by the previous 1NN scan. |
| otherball | Compare weights on the ImageNet50 graphs at 0.85 and 0.90. |
| ballrep | Repeat both near-tied ImageNet50 plain curves and three same-radius weights with seeds 1 and 2. |
| ballnoise | Repeat two weights on the ImageNet50 0.85 graph with symmetric and asymmetric noise. |
| stress, followup, humanradius | Check matched radii and the released selector. Followup index 0 replaces failed stress index 6. |
| selfvote, blend | Test how to value an improvement with few other beneficiaries. |

The checked-in scripts keep prior experiments read-only. The original four-point checks are retained. Only measured budgets enter a comparison. The same 14 budgets along one order are correlated. The full CIFAR-100N alignment is verified before applying the eligible subset, and its human-label measurements are always reported separately.

## Adaptive U-Herding audit

The first clean CIFAR runs of the optional released U-Herding variant are excluded from the comparisons. Shrinking the kernel bandwidth produced tied zeros in the matrix used to find nearest neighbors. The exact group reruns clean CIFAR with neighbors ranked on normalized features. Pending human and blend jobs use the same correction. The original RBF matrix still defines coverage. The two main families use separate fixed cosine neighbor lists and are unaffected. See [the numerical check](PROTOCOL.md#numerical-check-for-the-released-adaptive-selector).
