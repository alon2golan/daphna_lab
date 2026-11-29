# Native classifier on risk-only acquisitions

The acquisition rule sets MaxHerding's target weight to the conditional bootstrap flip probability `u`, compared with the matched `1+u` bootstrap arm. This program trains the original 300-epoch classifier at each 100-label increment through 2,000 on the risk-only arm's previously saved 45,000-pool purchases. It never selects additional images or uses clean replacement annotations.

`run.py` validates the native feature bank and split, the fixed human clean-vector alignment, the stored observation-vector hash, the original first 100 row IDs and answers, then every continuation batch's previous history, selected row IDs, observed annotations, and ordered membership hash. Each batch must have 100 distinct eligible new rows. The evaluator receives just the purchased prefix and has the same held-out 5,000 validation labels and 10,000 clean test images as the matched reference. Every saved result must reproduce the sparse history's membership key and clean-test 1NN accuracy (within 0.021 points for CPU/GPU ties). All 20 hashes are verified before training starts. The common 100-label model reuses and audits the reference's saved fit. Subsequent budgets use the released `evaluate.checkpoint` unchanged, with the original hyperparameters, batch order and test audit. Source revision `2659c225dd223bdfc623b6d88c1ac993e0316a27`.

Data come from `/cs/labs/daphna/tomn/projects/cifar100_broadcast_margin_20261129/sparse/results/<condition>_risk_only`. Outputs go to `/cs/labs/daphna/tomn/projects/cifar100_risk_native_20261129/trajectories/<condition>_risk_only/budget_####/metrics.json`. The native stock reference is `cifar100_herding_20261119/study`, the human reference is `cifar100n_expansion_20261129/herding/reference`, and the native direct `1+u` comparator is `cifar100_omega_bootstrap_20261129`.

| Condition | Native GPU job | Sparse source job |
|---|---:|---|
| CIFAR-100N human | 32713558 | 32713188_7, complete at launch |
| Clean | 32713550 | 32713188_1, complete at launch |
| Symmetric 50% | 32713551 | 32713188_13 |
| Asymmetric 50% | 32713552 | 32713188_19 |
| Symmetric 30% | 32713553 | 32713188_25 |
| Asymmetric 30% | 32713554 | 32713188_31 |
| Symmetric 20% | 32713555 | 32713188_37 |
| Asymmetric 20% | 32713559 | 32713188_43 |

The six incomplete histories use per-condition Slurm `afterok` dependencies. To rerun, copy the two scripts and `../snapshot_io.py` into the isolated cluster root, invoke `bash run.sh prepare`, then `bash run.sh verify cifar100n` to check the acquired observations without using a GPU, or `sbatch run.sh cifar100n` to train.

The human `1+u` direct control also replays its complete sparse acquisition history, verified across all 20 membership hashes. GPU job `32713676` writes to `cifar100_risk_native_20261129/trajectories/cifar100n_bootstrap` in an isolated experiment directory. Its independent dense acquisition job `32712741_14` follows this replay and can reuse each saved classifier only when the native full ordered membership hash matches. The released evaluator re-audits the actual weights and scores. The two human replay jobs have nice 0 and the symmetric-50% risk-only replay has nice 1; the other risk-only replays have nice 100.

The three priority jobs were reduced in place to two host CPUs each and one original GPU. The runner caps OpenBLAS, MKL and OpenMP to those two CPUs before importing NumPy or the native trainer. Acquisition, classifier architecture, CUDA training, random seed, sample order, validation set, optimizer, epoch count and reported evaluations use the same released settings.

The six lower-priority jobs were subsequently resized in place to the same two host CPUs and original GPU request. Their nice values stayed at 100. All saved acquisitions and training instructions are identical to the submitted study.
