# Raw-classifier outcomes

Residual-metric MaxHerding passed one registered raw cosine 1NN condition across the three banks. ImageNet50 clean won 14/14 budgets and averaged +0.75 percentage points against the strongest of six controls at each budget. It beat the global-covariance diagnostic by +0.77 pp (11/14). With the native 300-epoch MLP on exactly the same selected images, it lost all four clean checkpoints and averaged −1.72 pp. No noise condition met the native screen. All 20 independently computed 1NN accuracies from the native evaluator reproduced the initial readout.

On CIFAR the residual metric beat its raw MaxHerding parent at 14/14 budgets on both clean and fixed human labels using both feature banks. Clean gains were +1.31 pp (BYOL) and +0.65 pp (SimCLR). Against the stronger per-budget set of six published/matched references the clean deltas were −3.96 pp and −0.61 pp, respectively, with zero strict wins in either case. Global covariance improved more than local residual covariance on both CIFAR clean conditions. No CIFAR condition passed the six-reference criterion.

The paired files retain both covariance arms, all six references, source label hashes and strongest-reference identities. Results use one paired annotation/classifier seed. No expansion of the native fit grid was triggered.
