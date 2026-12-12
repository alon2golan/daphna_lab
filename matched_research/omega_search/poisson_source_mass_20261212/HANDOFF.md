# Reproduce the source-mass comparison

`PROTOCOL.md` contains the baseline, exact initialization correction, class balance, graph geometry, inductive extension, noisy-label conditions and decision rule. `RELATED.md` identifies the prior work on the individual components. `class_balance/PROTOCOL.md` freezes the subsequent decomposition and its separate criterion.

The original authors’ public file is pinned by SHA-256 in `model.py`. Fetch it to `/private/tmp/poisson-2020-graphlearning.py` for local replay, or place it under `authors/graphlearning.py` in an isolated Phoenix project of the same name.

```sh
curl --fail --location https://raw.githubusercontent.com/jwcalder/GraphLearning/43d4f65ade00d31e4daecd4fd18258c70aa08757/graphlearning.py --output /private/tmp/poisson-2020-graphlearning.py
```

The portable Python is `/private/tmp/gv-local-simclr-20261211/venv/bin/python`. Run `study.py fresh maxherding` and `study.py fresh probcover` independently. Actual STL uses `study.py stl21 maxherding` and `study.py stl22 maxherding`. `stl_controls.py stl21` and `stl_controls.py stl22` reproduce global/local prototypes, two published/matched Correct & Smooth settings on each, and frozen Iscen diffusion. `decompose.py BANK SELECTOR` reuses the parent’s cached Green response and verifies the parent predictions before scoring the within-class and class-only variants. `finish_local.py` resumes incomplete portable decomposition results.

The original-bank Phoenix project is `/cs/labs/daphna/tomn/projects/poisson_source_mass_20261212`; each bank contains its current Slurm job ID and historical audit. `sync.sh` retrieves compact completed records and sends no local changes. Regenerate the comparisons with `report.py` followed by `class_balance/report.py`. `verify.py` checks every expected native/ablation row and the complete four-budget external panel. Large feature banks and Green intermediates stay in their original caches; the tracked outputs are the audits, hashes, formulas, comparisons and reproducible code. Each row stores its original observed-label and membership identity.
