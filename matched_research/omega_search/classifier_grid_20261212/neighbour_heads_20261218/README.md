# Three neighbour classifiers on the dashboard histories

The three configurations come from the previous [validation choices](../ablations/neighbour_interpolation_20261218/RESULTS.md). All settings stay fixed across the entire grid. Only the classifier changes.

| Dashboard curve | Original configuration |
|---|---|
| D · Class covariance | `blend50_b30_both_r0.01` |
| B · Local 75 neighbours | `local75_l0.75_a1.25` |
| Local + Global · β=30 | `blend13_g0.4_b30` |

See [formulas](../../../../vast_herding_dashboard_20261120/CLASSIFIER_COMPARISON.md). All classifiers use the same observed labels as the original Local and Global curves, with seed and draw zero. The roster fixes the hash of the ordered training rows and labels, the annotation vector, test size and number of retained images. The NPC classifiers use only AUM-retained examples. The blend schedule uses the displayed label budget including filtered labels. Class covariance uses the population denominator and a Woodbury solve. A single example has zero class covariance.

The CIFAR-100 banks are BYOL and SimCLR. ImageNet50 uses BYOL. Each bank includes clean labels and symmetric and asymmetric noise at 20%, 30%, 40% and 50%. Both CIFAR banks also use the fixed official CIFAR-100N labels, separately. The shared `checked` loader matches the full human clean vector to the feature bank and verifies the noisy-label hash before subsetting. Only eligible training features determine the transformation. Each case uses the original clean test targets for counting correct predictions.

## Reproduction

1. From the repository root, run `PYTHONPATH=. python matched_research/omega_search/classifier_grid_20261212/neighbour_heads_20261218/roster.py`.
2. Copy the roster, geometry.py, evaluate.py, worker.sh and submit.sh into a new Phoenix folder beside the frozen `neighbour_10000_20261215` and `neighbour_interpolation_20261218` directories. These correspond to the long_grid and interpolation studies under ablations. The original NPC retention files and label manifests must remain in their pinned locations.
3. From that folder, run `bash submit.sh geometry`, then `bash submit.sh evaluate`. The second submission depends on successful completion of all three feature extraction jobs. Each of 29 evaluation tasks produces a CSV of integer correct counts. No test scores are used to fit or choose these models.
4. Copy results/ into this directory. From the repository root, run `PYTHONPATH=. python matched_research/omega_search/classifier_grid_20261212/neighbour_heads_20261218/publish.py` followed by `python vast_herding_dashboard_20261120/test_classifier_long.py`. The compressed dashboard CSV contains all original result rows, with integer counts and matching keys. The app divides by the test counts to display percentages.

## Checked snapshot

Phoenix jobs 33017034 and 33017037 produced 5,183 paired histories, or 15,549 accuracies. Of those histories 2,895 cover 100–2,000 labels. The longer curves run to 10,000, and Random on BYOL clean CIFAR-100 and CIFAR-100N extends to 25,000. In four ImageNet50 noise cases NPC stopped after AUM removed every label, leaving 67 unavailable budget points. No values were imputed.

On 2,340 overlapping seed-zero scores, 2,321 matched the earlier A–D counts exactly. The other 19 differed by one correct image at most (0.01 percentage points on CIFAR-100, 0.04 on ImageNet50). This dashboard uses the CPU replay consistently. The earlier ablation summary includes ten Random shuffles, whereas this view shows a single paired history.
