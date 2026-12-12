# Released U-Herding controls

## Completed fourteen-budget evaluation, December 12

All eight asymmetric trajectories now have original 300-epoch MLP and raw cosine 1NN accuracies every 100 labels from 100 to 1,400. Phoenix jobs 32913171 and 32913172 fitted the ten missing budgets per trajectory and reused the four original fits. All eight tasks returned exit code zero. The combined table contains 266 paired MLP and 1NN records, including 112 asymmetric records. The full-budget export checks each original score and membership before it adds the 80 new measurements. [Paired measurements](accuracy.csv) · [Means across budgets](available_summary.csv) · [Per-order results and receipts](full_exports/)

| Bank and evaluator | Asymmetric 20% | Asymmetric 30% | Asymmetric 40% | Asymmetric 50% |
|---|---:|---:|---:|---:|
| CIFAR-100 SimCLR, native MLP | 37.87 | 32.83 | 26.46 | 22.66 |
| ImageNet50 BYOL, native MLP | 73.85 | 67.29 | 54.09 | 44.96 |
| CIFAR-100 SimCLR, raw cosine 1NN | 36.36 | 31.40 | 26.38 | 23.21 |
| ImageNet50 BYOL, raw cosine 1NN | 63.56 | 56.13 | 47.86 | 41.39 |

Each entry is mean clean-test accuracy (%) over the same fourteen acquisition budgets and the original seed-zero noise draw.

## Initial four-budget native screen

Recovered 154 paired benchmark records directly from original saved classifiers and nearest-neighbor metrics. The 84 CIFAR-100 SimCLR records cover clean labels, symmetric 20–50% and fixed official CIFAR-100N. The 70 ImageNet50 BYOL records cover clean labels and the four symmetric rates. Each trajectory has 14 budgets from 100 to 1,400. Each reported MLP value matches the existing benchmark export. The new table also gives the recorded raw cosine 1NN value and the original order, membership, annotation and metrics-file hashes. The previously validated fixed-human fine-label vector has SHA-256 `fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319`. [Paired measurements](accuracy.csv) · [Means across budgets](available_summary.csv) · [Read-only archive reader](read_archived.py)

The initial asymmetric controls exited during Python startup. A missing helper search path was restored, and its exact source hash checked. The following generic GPU reservation failed during worker startup. All eight dedicated A10 trajectories completed on the pinned inputs. The 112 per-round checks verified the sampled candidates, acquired rows, observed labels and recovery history. Each bank had four distinct adaptive orders, with all 100 first selections exactly matching its prior published clean control. All 112 new cosine 1NN scores and all 32 new native 300-epoch MLP scores were verified. The combined export contains 266 raw cosine scores and 186 native MLP scores. The full CIFAR BYOL original released-U archive separately contains all ten conditions including asymmetric 20–50%. [Existing CIFAR BYOL archive](../../adaptive_coverage/published_uherding/accuracy.csv) · [Submitted job IDs](jobs.csv)

| Bank | Asymmetric 20% | Asymmetric 30% | Asymmetric 40% | Asymmetric 50% |
|---|---:|---:|---:|---:|
| CIFAR-100 SimCLR, native MLP | 36.53 | 32.02 | 26.51 | 22.56 |
| ImageNet50 BYOL, native MLP | 71.15 | 64.88 | 53.03 | 44.59 |
| CIFAR-100 SimCLR, raw cosine 1NN | 36.36 | 31.40 | 26.38 | 23.21 |
| ImageNet50 BYOL, raw cosine 1NN | 63.56 | 56.13 | 47.86 | 41.39 |

Entries are absolute test accuracy in percent, averaged over four MLP or fourteen 1NN budgets. Both CIFAR feature banks' human conditions remain separate from simulated noise. Every new MLP used its bank's original all-purchase head. The new records support matched comparisons on the original annotation realization and seed zero.
