# Published controls for the portable NPC prototype

Compare archived or newly trained 300-epoch native MLP accuracy to the frozen prototype transfer on identical banks, seed, eligible pool, cumulative budget and annotation vector. Match every CIFAR-100N full clean vector to its native bank before indexing. The original clean test labels score every method. Acquisition and readout training consume all selected observations in these controls.

| Method | Acquisition | Readout |
|---|---|---|
| Released U-Herding | Pinned authors’ candidate subsampling, adaptive bandwidth and margin algorithm. Every condition fits its own calibrated acquisition classifier after every 100 observations. The BYOL interface input name in the pinned loader denotes a feature slot, mapped to the actual pool features for each transfer. | Native MLP fitted on that arm’s labels. |
| TypiClust | Pinned authors’ optimizer. Cache a single label-independent trajectory per feature bank, using eligible examples only. Retain the original sklearn MiniBatchKMeans default of three starts and exact FAISS index. | Same native MLP. |
| Calibrated ProbCover | Identical archived eligible-only 95%-pseudo-pure radius selection and original raw ProbCover order. Raw fixed and calibrated orders coincide on ImageNet50, enabling direct reuse where membership and noise checks agree. | Same native MLP. |

Complete grid comprises 714 cells, covering clean and four symmetric rates on the three banks, plus official human labels on both CIFAR banks. Score 100/400/800/1400 first for each new trajectory, followed by the ten other 100-label increments. A membership cache hit requires the same bank, membership, noise condition, seed and cumulative budget. Every exported row includes annotation hash and provenance. Existing BYOL published baseline results and four calibrated checkpoints per condition were present before this run.

## Independent noise draws for the MaxHerding prototype

Keep training, split and optimizer seeds fixed at zero. Use independent frozen annotation draws 2026121201 and 2026121202 for each symmetric noise rate 20, 30, 40 and 50 percent on both CIFAR feature banks and ImageNet50. CIFAR vectors come from the paired NPC fresh-draw manifests. ImageNet50 uses the exact saved MaxHerding confirmation vectors and their source hashes. Clean and CIFAR-100N retain their existing fixed observations and matching published scores.

For each draw, bank, rate and U-Herding reference, acquire 100 at a time to 1,400, fitting the acquisition classifier only to the method’s own known labels. Evaluate the matched all-label native MLP at budgets 200, 400, 800 and 1,400. The two U-Herding references use different published/adapted selection policies: released U-Herding samples its candidate set and adapts the kernel bandwidth; the full-pool comparison uses the original native Gaussian cache and h=1. Require a separate exact replay of 200 archived selected rows and their labels on each bank before starting the fresh full-pool trajectories. Treat each acquired order as specific to its annotation vector. Model selection uses the existing native validation split and common classifiers, with all final metrics measured on the original clean test set.

A freshly retrained ImageNet50 reference head reproduced all first 200 members but swapped adjacent ranks 111–112 and 179–180. The archived-head replay separately checks every ordered rank against the original run. Fresh draws train their own classifiers throughout. BYOL and SimCLR fresh-refit replay directly reproduced all 200 ranks.
