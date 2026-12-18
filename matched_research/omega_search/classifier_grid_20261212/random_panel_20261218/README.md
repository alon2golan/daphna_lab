# Random coverage in Local and Global Neighbours

Random uses the seed-zero permutation of eligible indices for each of the three feature banks.
The 27 histories here complete the two special CIFAR-100 BYOL histories already in random25.
Each has the original 36 checkpoints, including all symmetric and asymmetric rates.
CIFAR-100N uses the fixed human vector. Check its matching clean vector before subsetting.
No AUM is applied to Random. The supervised control uses raw images, so both CIFAR encoders
share a fit after verifying the exact membership, annotation and test counts.

Run local_panel.py with the pinned feature cache and matching training targets to produce
random_panel.csv. This is how the published panel was made after the first cluster panel
jobs failed at startup. The dashboard tests also compare both heads against random seed zero
in the existing ablations. These checks cover 1,224 comparable counts across all budgets.
The ablation leaderboard averages ten shuffles. The main tab uses the one fixed shuffle.

Phoenix runs in random_panel_20261218 alongside the previous studies. Launch with
`bash launch.sh itai mlp supervised` and `bash image_launch.sh`. The first two use six
budgets per task. The supervised fits use one budget per task. Each job skips finished
records. Existing VAST code, graphs and frozen-MLP configurations are reused. ImageNet50
supervised uses a fresh ResNet-18, the ordered raw image files from the bank manifests,
90 epochs of SGD and clean validation every fifth epoch. Raw input cache stays on Phoenix.

Initial array IDs were 33016416, 33016417 and 33016418. The 112 VAST startup failures
were resubmitted as 33016614. ImageNet50 data preparation and training are 33016687 and
33016688. Earlier 25k single-fit retries were 33016407 and 33016408.
The dashboard sync checks completed records against their exact ordered labels and
existing graph hashes. Run `from vast_herding_dashboard_20261120 import random_panel as p`
and `p.pull()` in the dashboard Python environment for a manual refresh.
The CSV records a partial snapshot while training continues. Blank values are pending.
