# NPC transfer controls

Preparation and acquisitions use the archived NPC/Weighted NPC wrapper with the original AUM and both original selection policies. For each representation, the full clean training targets must match both the archived CIFAR-100 bank and the official CIFAR-100N clean vector before applying the 45k eligible-row indices. The official human fine labels and the synthetic labels are the same vectors used for the paired herding arms. The 10k test targets match the canonical clean CIFAR-100 targets.

The grid covers 100–2,000 labels at steps of 100. Each representation has 20 trajectories, ordered by condition (clean, CIFAR-100N, symmetric 20/30/40/50%, asymmetric 20/30/40/50%) and then by selector (NPC, Weighted NPC). The final history includes eligible-local and global indices and all observed labels in order, verified against all 20 saved acquisition prefixes. The common all-label MLP and 1NN consume these orders through the transfer study; the parallel released NPC readout uses its own AUM-filtered linear classifier.

Jobs submitted 8 December 2026 in `/cs/labs/daphna/tomn/projects/cifar100_covsplit_20261208/npc_code`:

| Bank | Input preparation | Acquisition array |
|---|---:|---:|
| Barlow Twins | 32845685 | 32845686 |
| MoCo v2+ | 32845687 | 32845688 |
