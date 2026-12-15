# CovHerding target weights · December 15

The [main comparison](http://127.0.0.1:18510/covherding) has nine variants and four references. The [ablation page](http://127.0.0.1:18510/coverherding-ablation) has the new methods. Choose **Accuracy vs. reference → ProbCover → Scorecard → Cosine 1NN** to inspect the paired gains and repetition studies. The [formula sheet](../../../vast_herding_dashboard_20261120/COVERHERDING_ABLATION.md) gives every weight and its parent.

## Main result

**Diminishing disagreement is a candidate for acquisition under noisy labels when evaluation uses every label and cosine 1NN.** The results do not support an overall SOTA claim. Netta's AUM-retained NPC remains stronger on both CIFAR-100 feature banks. The gains do not transfer reliably to the MLP or to clean labels.

For each target $j$ let $a_j$ be the closest labeled class, $d_j$ the number of its 13 nearest training peers whose predicted class differs from $a_j$, and $n_j$ the number of labeled images inside its ball. Each prediction uses the closest normalized mean of currently observed unit features per class. A labeled target gets no vote. All others get $d_j/(1+n_j)$, even if an existing ball covers them. Within a batch the first center to cover a target receives its entire vote. Other candidates then receive nothing from that target. The first 100 images match ProbCover exactly. A separate ablation uses $d_j$ with no discount. No relabeling, oracle check or test feature enters selection.

Each row below uses 100–1,400 labels in increments of 100. The two archived draws share the original train/test split and synthetic noise rates of 20/30/40/50%. Within each draw take the strongest of MaxHerding, classifier U-Herding on the full pool and ProbCover at the same budget. Average the two paired differences before counting wins. One first-batch tie per rate is common. Results below show wins / 56 and mean gain in percentage points.

| Bank | Against the three | Also including authors’ U-Herding | Against NPC alone |
|---|---:|---:|---:|
| CIFAR-100 BYOL | 51 (+4.00) | 51 (+3.99) | 2 (−6.78) |
| CIFAR-100 SimCLR | 51 (+2.25) | 51 (+2.25) | 7 (−6.21) |
| ImageNet50 BYOL | 50 (+4.25) | 46 (+2.58) | 56 (+16.37) |

See [the exact counts](discount.csv). The denominator is 56 throughout. **This is a follow-up** to the original [all-target disagreement check](confirmation.csv). These draws had already been inspected for those other variants. For the undamped version 153/168 gains were positive (+3.13 pp). The corresponding discounted result is 152/168 (+3.50 pp). The large NPC deficit on ImageNet50 is affected by severe rejection in the original BYOL run. The ImageNet50 radius 0.85 was selected on clean test data. NPC retains its original 0.65 throughout, so its comparison is contextual.

Including both U-Herding implementations gives **148/168 (+2.94 pp)**. Including NPC as well gives **48/168 (−3.55 pp)**. The [matched CPU MLP checks](cpu_pairs.csv) compare against plain ProbCover at 400, 800 and 1,400 labels. Under symmetric noise the diminishing disagreement rule won **5/36 (−1.30 pp)**. The undiscounted rule won 2/36 (−4.82 pp). Direct reopening with diminishing votes reached 22/36 (+0.25 pp), a small gain requiring more evidence.

A further [test on three unused draws](unseen.csv) compares the single fixed discounted formula with its matched parent, ProbCover. Each entry is the number of positive mean gains over three noise draws, followed by mean gain in percentage points. MaxHerding is also available in the file. There are no matching U-Herding or NPC acquisitions for these three draws.

| Bank | Symmetric, 56 pairs | Asymmetric, 56 pairs |
|---|---:|---:|
| CIFAR-100 BYOL | 49 (+4.38) | 36 (+0.65) |
| CIFAR-100 SimCLR | 52 (+3.08) | 39 (+0.22) |
| ImageNet50 BYOL | 52 (+8.17) | 49 (+4.27) |

The 50% asymmetric case on SimCLR won once, tied once and lost 12 times against ProbCover (−1.59 pp). The main [seed-zero table](paired_1400.csv) also includes negative clean results (3/42, −1.26 pp against the three) and official fixed human labels (25/28, +1.63 pp against the three). Never pool human labels with simulated noise. At 1,400 labels the weighted rule changes on average 806, 742 and 831 selected images for symmetric noise on BYOL, SimCLR and ImageNet50 respectively. The 14 nested budgets are not independent data points.

**What was held fixed.** [ProbCover](https://arxiv.org/abs/2205.11320) and [MaxHerding](https://arxiv.org/abs/2407.12212) are the parent acquisition rules. The study checks both full-pool and authors’ [U-Herding](https://arxiv.org/abs/2412.20644), and uses [NPC](https://arxiv.org/abs/2504.04506) with each budget's actual retained labels. The two main plots compare a common 300-epoch MLP and raw cosine 1NN. The published NPC linear readout is separate. Each bank uses the original label order, seed-zero acquisition and clean test targets. The exploratory filter check in peer.csv is separate. It holds the selection fixed and varies the retained subset. These are prototype and disagreement heuristics inspired by known coverage objectives. No priority or novelty claim follows from a literature search alone.

## Verification and reproduction

* [Frozen comparisons](CONFIRMATION.md), [100–2,000 scorecard](paired_2000.csv), [primary acquisitions](accuracy.csv), [two-draw scores](discount_scores.csv), [new-draw scores](unseen_scores.csv) and [CPU pairs](cpu_pairs.csv) contain the numbers. Ordered eligible-pool indices are in selected_indices.npz with SHA-256 receipts in order_keys.csv. No raw feature bank or private label vector is committed.
* Reuse the validated lab caches in selection_pilot_20261212, classifier_grid_20261212/ablations and the sparse parent caches listed in max_weight.py. The input audit verifies each complete clean CIFAR-100 vector and the pinned human fine-label vector before subsetting. Radius 0.65 is fixed for both CIFAR-100 banks. The ImageNet50 0.85 graph is independently hash-checked.
* Run test_weight.py and reproduce the original grid with replay.py. The exact integer update subtracts each newly covered target's weight from every neighboring candidate. It checks the entire unit order. Validation labels only served model development. The persisted original test scores are exploratory. The pilot includes 38 weights and 9,980 measured budget points. Candidate sets and original controls have matching annotation hashes, labeled membership fingerprints and cold starts. The separate label-filtering ablation uses peer_check.py.
* fresh_inputs.py prints a manifest into the temporary cache. Pull the named annotation vectors, 1NN reference histories and fitted AUM masks from the same pinned Phoenix project root. Run fresh.py and then fresh.py --discount. Run unseen.py and unseen.py report using the original laboratory noise generator and verified superclass groups. It replays the entire original synthetic noise panel before generating new draws. Fixed CIFAR-100N is rerun once per applicable experiment and checked for identical membership.
* The CPU comparison uses the pinned unmodified training routine on both selections. Use local_check.py for each bank, the original validation indices, and 400/800/1,400-label budgets. Use plan.py to write the five task lists. For Phoenix, stage train.py, export_live.py, job.sh, submit.sh, the task manifests, archive_native.csv and the selected order files under cov_weight_20261215. The scripts check full-bank annotation provenance again. Each submit.sh invocation records an array ID and refuses to replace an existing receipt. Published U continues saved histories at 1,400 on SimCLR and ImageNet50 and checks each earlier membership. The new Barlow Twins and MoCo controls run from zero. The local dashboard checks for new results using the existing SSH socket while open. Use sync.sh for a manual archival pull.
