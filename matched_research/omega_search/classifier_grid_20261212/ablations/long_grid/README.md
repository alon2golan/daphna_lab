# Extending the Local and Global study to 10,000 labels

[Neighbour ablations](http://127.0.0.1:18510/neighbour-ablations) · [Local and Global Neighbours](http://127.0.0.1:18510/classifier-comparison) · [Local vs. paper classifiers](http://127.0.0.1:18510/paper-classifiers)

## Budget recommendations

See [winners by budget](BUDGETS.md) or open **Accuracy → Budget winners** in the app. Choose **MaxHerding + ProbCover** to see the active-learning results alone. The original ten candidates and the pooled validation choices below predate the three-way breakdown.

## Initial validation choices
 This changes inference only. All methods within a comparison reuse identical images, observed labels and test targets.

| Range | Selected classifier | Labels | Test accuracy | Gain over original Local | Gain over original Global | Gain over the better original at each point | Wins over both |
|---|---|---|---:|---:|---:|---:|---:|
| 100–1,400 | Revised Local | Clean | 62.184% | +0.771 | +1.663 | +0.548 | 96/126 |
| 100–1,400 | Revised Local | Symmetric | 55.532% | +0.867 | +3.102 | +0.776 | 448/504 |
| 100–1,400 | Revised Local | CIFAR-100N | 45.277% | +0.514 | +1.397 | +0.363 | 69/84 |
| 2,500–10,000 | Budget-weighted scores | Clean | 69.380% | +2.013 | +0.630 | +0.630 | 141/144 |
| 2,500–10,000 | Budget-weighted scores | Symmetric | 67.617% | +1.448 | +0.529 | +0.483 | 538/576 |
| 2,500–10,000 | Budget-weighted scores | CIFAR-100N | 55.654% | +1.318 | +0.439 | +0.408 | 93/96 |

All gains are percentage points. The comparison bound takes the higher of the two original measured accuracies at each bank, acquisition, budget and noise rate, after averaging ten random shuffles within Random. The classifier never sees that choice. The three banks are CIFAR-100 BYOL, CIFAR-100 SimCLR and ImageNet50 BYOL. The symmetric rates are 20%, 30%, 40% and 50%. Human noise applies to the two CIFAR banks. These are the matched ablation selectors Random, MaxHerding and ProbCover only. New U-Herding and NPC histories are separate from the ablation averages.

### Formulas

For unit feature z and mean training feature m, let D be the covariance of the differences between each training vector and the mean of its 13 closest other training vectors. Let τ be the mean eigenvalue of D. Let G be the covariance of the training vectors themselves. Use u for unit normalization.

- Original Local transforms z to $u(D^{-1/4}(z-m))$. Original Global replaces D with G.
- Revised Local uses $u((D+3\tau I)^{-5/4}(z-m))$. Only the exponent changes from the previous regularized inverse. This is the single common validation choice across the two ranges, selected from the 182 follow-up settings.
- For each classifier independently, sum the transformed examples per observed class, normalize each sum and score each class by cosine similarity to the transformed query. Exclude unseen classes.
- For the blend, compute revised Local scores and Global scores using exponent 0.4. For B labels and C possible classes, let $r=B/(B+30C)$. Predict the class with highest $(1-r)s_L+r s_G$. At 3,000 labels on CIFAR-100 or 1,500 on ImageNet50 both scores receive equal weight. This is a score blend. The original covariance-interpolation controls remain separate.

### Where the result is weaker

The revised exponent adds +0.141 pp clean and +0.142 pp symmetric over the previous regularized Local at low budgets. On clean SimCLR it trails the pointwise better original by 0.123 pp in that range. Enlarging the neighbourhood to 100 at λ=0.5 and α=0.75 helps low-budget symmetric noise (+0.979 pp against Local) but gains only +0.267 at larger budgets. On clean large budgets the blend is just +0.029 pp over Global with α=0.4, and trails it by 0.129 pp at 10,000. At low budgets under symmetric noise the blend loses 0.312 pp to revised Local. The preferred classifier changes with the budget.

The two additional symmetric draws give revised Local 998 wins in 1,008 low-budget comparisons against original Local (+0.812 pp). At 2,500–10,000, the blend wins 1,059 of 1,152 against original Global (+0.465 pp). Against the better of the two originals, these counts are 913/1,008 and 1,039/1,152. Each draw contributes separately here. The app's combined repeats average before counting wins.

The ten leaders use validation data only. The budget-dependent blend was motivated by the test crossover, then selected on validation. Choices across budget regimes are retrospective. The extra draws reuse test images. Acquisitions share features and budgets are nested. No independent SOTA claim.

## Read the data

- [Protocol](PROTOCOL.md) and [ten starting variants](locked.csv)
- [Complete follow-up design](design.json), [validation scores](followup_validation.csv), [frozen choices](winners.json) and [blend selection](blend_validation.csv)
- [Every matched change per leader](per_parent.csv), [all rankings against Local](rankings.csv), [cross-comparisons](comparisons.csv) and [transfer by feature bank or acquisition](transfer.csv)
- [Counts checked against prior scores](audit.csv), [input digests](input_checks.csv), [independent NumPy replay](replay_long.csv). All 162 replayed endpoint counts agree exactly with their archived score-blend worker. Different CPU and GPU implementations can differ by a single correct prediction. The previous uncorrected score-blend pilot normalized the wrong dimension. It failed the control check and was discarded. The corrected scores live under scores_mix only.

For the app, select the range first. The **Ten validation leaders** family under **Scorecard** compares each selected refinement directly with its own starting variant. **One change per leader** shows every controlled alternative. Use the **Better original Local or Global · hindsight** reference to compare against both originals at each point. The app ranks only variants with complete measurements across the selected range. Individual noise rates are available.

## Reproduce

From this directory use Python with NumPy and pandas for the aggregate files.

```sh
python3 lock_followup.py
python3 assemble.py
python3 report.py
python3 regimes.py
python3 sensitivity.py
python3 budget_report.py
python3 test_counts.py
python3 test_regimes.py
python3 ../../../../../vast_herding_dashboard_20261120/test_neighbour_ablations.py
python3 ../../../../../vast_herding_dashboard_20261120/test_classifier_long.py
python3 ../../../../../vast_herding_dashboard_20261120/test_paper_classifiers.py
```

Use the lab cache to run `verify_input.py`, `replay_long.py` and `replay_within.py` for independent data checks. The middle-budget replay uses double-precision NumPy and reconstructs the class means directly.

To rerun on Phoenix, first prepare the previous study and use its verified cache. Run stage.py in the study environment to check the full CIFAR-100N alignment and validate old U-Herding prefixes, then variants.py and port.py. Upload the resulting scripts, locked.csv and initial order files to a fresh study folder. common.py points to the pinned earlier inputs. Run the commands in launch_order.md in sequence. No model features, raw annotations or individual image IDs are included in the public study files.

For the lab's running study use `bash refresh.sh publish` to sync the current counts, rerun input and UI checks, and publish without restarting unrelated pages. The helper uses the established Phoenix socket. The launcher stores each array ID once. Native fits can resume on the same memberships. At 9,047 ImageNet50 ProbCover covers the full graph, so the last two checkpoints use lowest unused IDs for the zero-gain tie. NPC reloads its archived decision, classifier state and RNG at the last usable budget, replays the fit, then uses unmodified 100-label queries and AUM filtering. A zero-retained round ends that single history. No imputation is used.
