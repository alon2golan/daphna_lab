# Published controls for the portable NPC prototype

Compare archived or newly trained 300-epoch native MLP accuracy to the frozen prototype transfer on identical banks, seed, eligible pool, cumulative budget and annotation vector. Match every CIFAR-100N full clean vector to its native bank before indexing. The original clean test labels score every method. Acquisition and readout training consume all selected observations in these controls.

| Method | Acquisition | Readout |
|---|---|---|
| Released U-Herding | Pinned authors’ candidate subsampling, adaptive bandwidth and margin algorithm. Every condition fits its own calibrated acquisition classifier after every 100 observations. The BYOL interface input name in the pinned loader denotes a feature slot, mapped to the actual pool features for each transfer. | Native MLP fitted on that arm’s labels. |
| TypiClust | Pinned authors’ optimizer. Cache a single label-independent trajectory per feature bank, using eligible examples only. Retain the original sklearn MiniBatchKMeans default of three starts and exact FAISS index. | Same native MLP. |
| Calibrated ProbCover | Identical archived eligible-only 95%-pseudo-pure radius selection and original raw ProbCover order. Raw fixed and calibrated orders coincide on ImageNet50, enabling direct reuse where membership and noise checks agree. | Same native MLP. |

Complete grid comprises 714 cells, covering clean and four symmetric rates on the three banks, plus official human labels on both CIFAR banks. Score 100/400/800/1400 first for each new trajectory, followed by the ten other 100-label increments. A membership cache hit requires the same bank, membership, noise condition, seed and cumulative budget. Every exported row includes annotation hash and provenance. Existing BYOL published baseline results and four calibrated checkpoints per condition were present before this run.
