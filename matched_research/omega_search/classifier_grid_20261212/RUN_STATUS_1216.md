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

## 12:45 cutoff checkpoint

All 1,826 extended datasets of labels have verified Local, Global and 1NN results. All 1,794 planned extended MLP comparisons finished. The additional 32 random-selection points omit MLP by design. All 4,109 valid four-acquisition rows across the original and extended budgets have MLP scores. Of the 4,181 feasible protected VAST fits, 4,144 were matched and accepted. Of the 37 remaining scores, 36 are for the four acquisition methods and one is a random control. At 12:45, 16 tasks in arrays 32985463 and 32985633 were still running. The separate ImageNet50 NPC sensitivity sweep is ongoing. Existing tasks were left in place. Do not double-submit. The live classifier screen checks for further verified results while open.

On complete matched rows in the 100–1,400 range, test accuracies were as follows. These include the four active selection methods. VAST gaps still change which rows are available.

| Labels | Rows | 1NN | MLP | VAST | Global | Local |
|---|---:|---:|---:|---:|---:|---:|
| Clean | 166 | 56.445 | 58.844 | 61.239 | 61.592 | 62.089 |
| Symmetric | 661 | 39.395 | 47.077 | 50.981 | 52.319 | 53.953 |
| Asymmetric | 657 | 36.563 | 38.972 | 41.462 | 42.821 | 43.936 |
| CIFAR-100N | 111 | 38.308 | 40.116 | 43.304 | 46.188 | 46.588 |

The [fixed blend](http://127.0.0.1:18510/neighbour-ablations?study=fixed-blend) view now reproduces the original validation choices above. It freezes those parameters for both additional runs and averages each paired accuracy across runs before counting strict wins over the stronger of original Local and Global. For clean, symmetric and human labels, repeat means win 293/324 (+0.532), 1,156/1,296 (+0.510), and 196/216 (+0.352). The symmetric gain drops to +0.110 on CIFAR-100 SimCLR with only MaxHerding and ProbCover. The clean and human annotations stay fixed. Their two repeat runs change only random selection. These are the same test images, and the selection of validation variants followed earlier exploration.

## 13:42 final VAST refresh

All 27 recovery tasks finished successfully. The final Phoenix export contained 4,181 feasible VAST fits. All 4,144 earlier scores matched the saved data, with 37 additions. Of these, 36 complete the active selections and one completes the separate random control. The dashboard shows all five classifiers in [Local and Global Neighbours](http://127.0.0.1:18510/classifier-comparison).

Mean clean-test accuracy in percent over 4,109 matched active-selection rows. Each reported bank, selector, noise condition and budget receives equal weight. The selectors are ProbCover, MaxHerding, U-Herding and NPC using its retained labels. Banks are CIFAR-100 BYOL, CIFAR-100 SimCLR and ImageNet50 BYOL. Only the two CIFAR banks have fixed human labels. Synthetic rates are 20, 30, 40 and 50%. Each evaluation uses the original draw and seed zero. Random controls have no MLP. Empty NPC sets have no feasible classifier fit. Neither enters these averages.

| Budget | Labels | Rows | Local | Global | Protected VAST | MLP | 1NN |
|---|---|---:|---:|---:|---:|---:|---:|
| 100–1,400 | Clean | 168 | 62.339 | 61.841 | 61.496 | 59.120 | 56.666 |
| 100–1,400 | Symmetric | 672 | 54.223 | 52.558 | 51.273 | 47.341 | 39.571 |
| 100–1,400 | Asymmetric | 672 | 44.394 | 43.262 | 41.925 | 39.405 | 36.858 |
| 100–1,400 | CIFAR-100N | 112 | 46.658 | 46.255 | 43.371 | 40.175 | 38.314 |
| 100–10,000 | Clean | 432 | 65.201 | 65.786 | 64.948 | 64.785 | 59.475 |
| 100–10,000 | Symmetric | 1,714 | 60.052 | 59.765 | 58.131 | 56.259 | 42.170 |
| 100–10,000 | Asymmetric | 1,675 | 49.061 | 48.935 | 46.897 | 45.162 | 39.007 |
| 100–10,000 | CIFAR-100N | 288 | 51.030 | 51.320 | 47.765 | 46.566 | 40.034 |

Local wins on average at 100–1,400 for each of the four selection methods across the three banks. The result varies by bank and rate. For instance, Itai leads Local by 0.846 points on clean ImageNet50 at 100–1,400. Across 100–10,000 at asymmetric 50%, Itai reaches 32.469 compared with 32.241 Local and 32.225 Global. Nested budgets share labels and test images.
