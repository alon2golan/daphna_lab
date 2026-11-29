# Archived dashboard methods on CIFAR-100N

All original families retain their own seed, clean validation split, eligibility rules, classifier and budget grid. The complete observed pool comes from the verified human annotations in the parent study's inputs directory. The balanced study keeps its original class-balanced initialization from clean training strata, as in its comparator. The fixed-depth study consumes its paired balanced preparations. Only the archive-only clean-count artifact, unused by the evaluated policies, rounds the fractional expected clean count to the nearest integer.

| Family | Coverage | Final Slurm job |
|---|---|---|
| Balanced selection | Budgets 100–2,000 in steps of 100, all nine original policies | 32712379 |
| Balance with fixed depth | Same 20 budgets, three policies at depths 5, 7, 9 and 11 | 32712380 |
| JS original references | MaxHerding, UHerding and original one-step JS | 32712337 |
| JS comparison | Ten new trajectories plus the four original reference mappings (observed and soft one-step both use one-step JS) | 32712339 |
| JS broadcast extension | Disagreement weighting at depths 5, 7 and 10 | 32712340 |

All JS trajectories evaluate each 100-label checkpoint through 2,000. Human-label classifier caches are isolated from previous experiments. Plans and outputs live under `/cs/labs/daphna/tomn/projects/cifar100n_expansion_20261129/herding`. The scripts operate against each family's pinned original cluster checkout. Fixed depth depends on its matching balanced cell; follow-up JS uses the native first batch from the human-label JS reference. The initial balanced submission and its dependent fixed-depth submission were superseded when an archive-only helper rejected a nonintegral expected clean count.
