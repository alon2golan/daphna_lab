# Local and Global Neighbours · 16 December

[Comparison](http://127.0.0.1:18510/classifier-comparison) · [Ablation](http://127.0.0.1:18510/neighbour-ablations) · [Paper controls](http://127.0.0.1:18510/paper-classifiers)

The initial December 16 refresh verified 3,977 protected VAST fits and 1,810 extended classifier points. All 243 previous live VAST scores and 1,136 live long records matched on selection ID, labels, seed, fitted set and score. Draws and human labels are separate. The main page now checks Phoenix in a worker thread to avoid dropping updates when the export takes more than 35 seconds. Keep missing points blank. Run classifier_sync.py from the live dashboard folder to refresh manually with the existing Phoenix SSH connection. The integrated page refresh uses the same verifier.

The grid scheduled 4,227 VAST fits. The 46 unreachable points on the NPC continuation had empty retained sets. The ImageNet50 NPC trajectories stopped at 2,500, 2,200, 1,600 and 3,500 under asymmetric 30%, 40%, 50% and symmetric 50% respectively. The acquisition protocol cannot train on zero labels. The 204 recoverable missing VAST fits correspond to 27 original task indices. The first retry left task 77 running on 32985463. The 26 failed shards restarted under 32985633. The ImageNet50 U-Herding MLP jobs 5, 8, 11 and 29 restarted under 32985634 after 32985464 failed. Missing SimCLR U-Herding symmetric 30% extended classifier panel 10 restarted under 32985635. The corrected jobs use a local working directory before mounting the project. The earlier optional NPC filter sweep continues separately. Do not resubmit completed tasks.

The [class metric repeats](ablations/class_metric/repeat_summary.csv) combine the two extra draws before counting strict wins. On clean data the weak inverse improved Local in 231/324 paired cells (+0.283 pp) and Global in 238/324 (+0.288). It lost 0.981 and 0.960 points on symmetric noise and 0.918 and 0.712 on human annotations. Direct covariance weighting lost 18.95 and 19.97 on clean data. Removing final support normalization from Local changed clean and symmetric scores by −0.011 and −0.007. The same test images and many training labels recur. Use the 509 main variants for the main study and 106 available repeat variants under Both repeats. To rebuild, run collect_repeats.py inside ablations/class_metric with the 432 saved input files. [Earlier budget choices](ablations/long_grid/BUDGETS.md) were selected on the original 460-setting sweep.

At the initial sync, on complete five-classifier comparisons over 100–1,400 labels, averaging the available points across the four acquisition methods, original Local and protected VAST reached 62.16% and 61.31% clean (156 pairs), 53.77% and 50.81% symmetric (592 pairs), 43.90% and 41.50% asymmetric (589 pairs) and 46.61% and 43.32% human (108 pairs). These are provisional means on the available subset. Recalculate when the outstanding fits arrive.

The recovered SimCLR panel was verified and merged at 12:12. All 1,826 valid extended classifier points are present. The 64 ImageNet50 MLP and 204 protected VAST fits are separate recoveries. Random selection has no MLP by design.

## 12:23 snapshot

4,040 of 4,181 feasible VAST fits and 1,768 of 1,794 extended MLP fits passed verification. All 26 outstanding MLP fits are ImageNet50 U-Herding at 7,000–10,000 labels. The remaining 141 VAST fits include the separate random controls. All 27 VAST tasks and four MLP continuations were still running at 12:24. The [live comparison](http://127.0.0.1:18510/classifier-comparison) checks for verified additions every three minutes while open.

The following means use only complete rows among the four acquisition methods, one original draw, 100–1,400 labels. The methods use the same labels in each row. The comparison may change as fits finish.

| Labels | Pairs | 1NN | MLP | VAST | Global | Local |
|---|---:|---:|---:|---:|---:|---:|
| Clean | 156 | 56.50 | 58.86 | 61.31 | 61.60 | 62.16 |
| Symmetric | 622 | 39.44 | 47.03 | 50.94 | 52.29 | 53.91 |
| Asymmetric | 615 | 36.42 | 38.73 | 41.25 | 42.52 | 43.66 |
| CIFAR-100N | 111 | 38.31 | 40.12 | 43.30 | 46.19 | 46.59 |

### One classifier per regime

In [neighbour ablations](http://127.0.0.1:18510/neighbour-ablations), use All three banks, All three acquisitions, the original draw and all 36 budgets. MaxHerding, ProbCover and the average random shuffle each receive equal weight. Pick one of the 509 settings by mean validation accuracy over each regime, then compare it on test to the stronger of original Local or Global separately in each cell. This differs from optimizing separately within budget bands. All three choices use Local + Global with alpha 0.4. These are inference improvements on fixed labels.

| Regime | Beta | Strict wins | Mean gain (pp) |
|---|---:|---:|---:|
| Clean | 15 | 295/324 | +0.539 |
| Symmetric 20–50% | 60 | 1,147/1,296 | +0.557 |
| CIFAR-100N | 30 | 196/216 | +0.355 |

The best weak inverse class correction on the main clean grid improves Local by +0.308 points and Global by +0.300. It costs 0.955 and 0.926 points under symmetric noise, consistent with the additional draws above. This ablation grid has no asymmetric sweep. The main classifier comparisons do.
