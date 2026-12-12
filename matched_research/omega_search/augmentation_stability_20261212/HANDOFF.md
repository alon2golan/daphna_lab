# Reproduce or collect flip-weighted ProbCover

The 14-batch acquisition orders and their audits are in `cifar/orders/`, `stl/orders/` and the matching `*_audit.json` files. `features.json` in each bank records the frozen checkpoint and the canonical and flipped feature hashes. `inputs.json` pins the trained and evaluated data. `native/` contains independent GPU results, one file per bank, condition, draw and method group. `cpu_checks/` is a separate, supplemental CIFAR CPU evaluation.

With the existing authenticated Phoenix socket, this command downloads result files, validates the matching 1NN predictions and refreshes `RESULTS.md` plus the CSV tables. `--watch` stops once all 3,024 native method/checkpoint cells are present.

```sh
/private/tmp/gv-local-simclr-20261211/venv/bin/python matched_research/omega_search/augmentation_stability_20261212/collect.py --watch
```

The Phoenix directory is `/cs/labs/daphna/tomn/projects/augmentation_stability_20261212`, with group IDs in `cifar/jobs/` and `stl/jobs/`. Remaining CIFAR released U-Herding orders run on physical A10 GPUs. Each round can resume from its stored indices and random-state replay. An absent transfer or inactive socket cannot delete local or remote results. `report.py` and `write_results.py` also work directly on the local checkpoint files without SSH.

To repeat feature and order generation, `features.py` takes `cifar` or `stl`. `acquire.py` takes the bank and one of `prepare`, `unit`, `flip`, `neighbor`, `permuted`. Those scripts use the original source and data hashes in the preceding portable SimCLR studies, local uncommitted large feature caches, and the published selector. `pack.py` produces the exact observed-label vectors and classifier inputs consumed by `native.py`. [Full prospective protocol](PROTOCOL.md).
