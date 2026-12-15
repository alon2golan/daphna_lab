# Local neighbours versus published decision rules

[Dashboard](http://127.0.0.1:18510/paper-classifiers) · [Decision rules and original sources](../../../../vast_herding_dashboard_20261120/PAPER_CLASSIFIERS.md) · [Matched scores](../../../../vast_herding_dashboard_20261120/paper_classifiers.csv) · [Summary](summary.csv)

Each row uses one frozen encoder, acquisition, condition, ordered labeled set and test split. [Bae et al.](https://arxiv.org/pdf/2311.02879) evaluated SimpleShot and ProtoNet, [Bateni et al.](https://arxiv.org/pdf/2201.05151) evaluated Simple CNAPS, and [Pezeshkpour et al.](https://openreview.net/pdf?id=p3m_WpN0rEX) used ProtoNet and Simple CNAPS. Count each shared classifier only once. These experiments compare the inductive rules using our fixed BYOL or SimCLR vectors. They omit the papers' training procedures, task-specific encoders, few-shot episodes, query rules and transductive refinement. Results cannot establish superiority over those full systems.

The study includes 100 to 2,000 labels in steps of 100. For NPC, each budget loads the original AUM-retained set, including any singleton classes. The ImageNet50 asymmetric 50% NPC history ends at 1,500 when the subsequent filter keeps zero images. Keep this end point, with no imputation. ProbCover uses the prior exploratory clean-test sweep (0.65 on both CIFAR banks and 0.85 on ImageNet50). NPC keeps 0.65. The labels used to score predictions are always clean. The CIFAR loader checks the full clean training vector against the human release and validates the official annotation hash before subsetting.

Each condition uses one archived draw and seed. Gains are mean paired percentage point differences. The counts describe correlated budget checkpoints. The best-of-three diagnostic takes the maximum accuracy of the three reference rules separately at each checkpoint. It uses hindsight and is not a deployable classifier. Report the human results separately from synthetic rates.

## Rebuild

Use the study Python environment with NumPy, pandas and SciPy in this directory. Reuse the [validated private cache](../README.md), [retained NPC snapshots](../npc/README.md) and ImageNet50 order from the 0.85 study, as for the existing dashboard. These inputs stay outside git.

1. Run `python test_heads.py` for a dense-inverse cross-check of the optimized covariance distances including singleton classes. The implementation diagonalizes the task covariance once and uses the Woodbury identity for class-specific residuals.
2. Run `python run.py byol`, `python run.py simclr` and `python run.py imagenet50`. These verify every membership and annotation hash against the archived scores. Run `python control.py` to verify all local accuracies independently and remove only the whitening transform for a matched cosine control.
3. Run `python collect.py`. It rejects an incomplete grid or any difference in the Local replay. Only the merged export and summary are needed in git. Use the dashboard environment to run `python ../../../../vast_herding_dashboard_20261120/test_paper_classifiers.py`. The adjacent publish script installs just this page in the live dashboard.
