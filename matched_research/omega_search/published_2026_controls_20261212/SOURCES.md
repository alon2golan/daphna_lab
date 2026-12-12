# Reproduction and checkpoint locations

Clone the [official DAEM repository](https://github.com/yzc060202/DAEM) at commit `cd56060a7397df9065ad779e8ef2889589575f90`. The following paths and SHA-256 hashes pin the selector and the experimental settings.

| File | SHA-256 |
|---|---|
| deep-al/pycls/al/UMMD.py | 91e18ba524ed5eb7a039cee4d8688e3588750f7b0161150cd547e006bfc1f053 |
| deep-al/pycls/al/ActiveLearning.py | 26a83e88b0e2a8ad6b585ae0a735be1f1e4b5387754023cacbcbe8687479f568 |
| deep-al/tools/scripts/run_budget.sh | 96535dc6dce50be605117864839cc7e17eaffa3d05654d080866c15e880922d2 |
| deep-al/pycls/datasets/data.py | 9cca48697c4b32be636825da954c65b3ae8734e0facbc914ce67c52ef8a434c2 |
| LICENSE | e66c269d4819aaab34b49ef5220c4ddab6756f21bb5180761a4eb8561f2b7bbd |

For local independent full SimCLR, set `DAEM_SOURCE` to the checkout's `deep-al/pycls/al/UMMD.py` and use `bash fresh.sh` with the existing feature bank and native Python environment. Each output archive keeps the actual selected IDs, observed labels, annotation hash, seed, warm start, chooser RNG states and bandwidth trace. Within each trajectory the native classifier fits only the labeled data acquired so far. The entire matching CIFAR-100N clean vector is verified before applying the eligible-row subset.

Phoenix uses the independent workspace `/cs/labs/daphna/tomn/projects/published_2026_controls_20261212`. The original licensed selector and LICENSE are present under `authors/`. Independent CPU selection arrays and original native GPU evaluator arrays cover 10 CIFAR-100 SimCLR and nine ImageNet50 BYOL settings. The original launcher received 32914157/32914158 and 32914159/32914160. The archive oracle detected a redundant read of already observed labels, so the correction carries the known labels forward and requests each new batch once. Repaired DAEM selection/native receipts are 32914222/32914223 (CIFAR) and 32914224/32914225 (ImageNet). Condition locks keep recovered jobs distinct. The current selection runner has successfully passed 1,000 labels on each original bank.

Run `bash sync.sh` and `python report.py` to publish new original scores and compare methods on exact annotation hashes and seeds. Fresh native reference checkpoints after random initialization are 800 and 1,400. Original native references cover all nine active checkpoints from 600 through 1,400. See [predeclared method details](PROTOCOL.md), [per-budget stats](paired.csv) and [GOAT-AL source audit](GOAT_AL.md).

After observing that paper MaxHerding and DAEM have different warm starts, we added the explicitly supplementary `warm_max.py` contrast on fresh SimCLR. It gives Gaussian MaxHerding DAEM's exact first 500 labeled images, then switches only the acquisition objective for the remaining 900 selections. It reproduces the ordinary MaxHerding trajectory from its own first 500 as a selector check. Both active methods use the same evaluator. The original-budget comparison to ordinary paper MaxHerding remains separately reported.

CPU jobs 32914357 and 32914358 apply the previously frozen local and global prototype classifiers to both original DAEM and MaxHerding acquisitions. Each checks archived MaxHerding scores before reporting the same-head acquisition difference. The same DAEM labels also give a within-selector comparison of local and global prototypes against the native MLP. The 500 initial picks differ for original DAEM and stock MaxHerding. [Same-head comparisons](research_vs_daem_regimes.csv) · [Same-label head comparisons](same_daem_labels.csv)

All 19 original DAEM orders and their 19 random controls finished. Four ImageNet50 shell launchers returned a stale NFS handle after their Python processes had saved both 1,400-image orders and all 1NN scores. The independent label/membership and prototype audits verified the saved outputs. Recovered native array 32914812 scores those four cases without repeating acquisition. Native jobs request 16 GB of host RAM after the same evaluator peaked at approximately 1.1 GB in Slurm. The published selector uses the native training pipeline for its acquisition head on CPU and the original archived evaluator on GPU for its primary test score.

Independent CPU jobs 32914738 (CIFAR) and 32914813 (ImageNet) repeat the 300-epoch seed-zero native head for DAEM and all three core reference selectors at 800 and 1,400, with clean and 20%/50% symmetric noise and CIFAR's official fixed human labels. The CPU table uses only CPU-trained scores for all four arms and records differences from archived GPU control scores separately. Its own array checks do not substitute for the original GPU evaluation. [Same-CPU comparison](cpu_native_paired.csv)

At the 13:15 Phoenix disconnection, the completed CIFAR clean and symmetric 20% CPU task logs had shown all four methods. Completed Slurm 32914738_0 printed ProbCover 46.85% and 49.84% at 800 and 1,400. Slurm 32914738_1 printed 41.61% and 45.00%. The last synced atomic CSVs for these two tasks contained their DAEM, MaxHerding and U-Herding rows. Including the subsequent ProbCover log values, DAEM trailed the strongest of the three at all four checkpoints by 2.48, 0.25, 2.62 and 1.25 percentage points in clean-800, clean-1,400, symmetric20-800, symmetric20-1,400 order. Rerun `sync.sh` when gateway access returns to import the full source CSVs.
