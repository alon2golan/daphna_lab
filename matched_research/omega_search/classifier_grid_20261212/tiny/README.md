# Tiny ImageNet BYOL · five classifiers

[Accuracy](accuracy.csv) contains the original 14 budgets from 100 to 1,400, with clean labels and symmetric 20%, 30%, 40% and 50% noise. The archived choices cover four methods across 280 checkpoints. The official 10,000 validation images serve as the final test set. The separate 10,000-image training holdout remains outside acquisition and supplies native classifier validation. The eligible pool comprises 90,000 training images. Each checkpoint uses all observed labels on the archived image order.

- MaxHerding and full-pool classifier U-Herding share the same 100-image start. U-Herding has its own observed-label history under each noise vector.
- Plain ProbCover uses the historical 0.65 radius. The calibrated selector uses 0.40, the largest grid value reaching 95% pseudo-class purity. Measured purity was 97.15%.
- The archive contains no Tiny ImageNet NPC trajectory, asymmetric trajectory or budget over 1,400. Those combinations remain absent.

The cosine 1NN, 5NN and two covariance prototypes follow the same [classifier definitions](../extra/README.md). The report validates ordered labeled memberships and noise hashes against the original [reference records](../../prototype_maxherding_20261211/tinyimagenet/references.csv). The old MaxHerding local and global percentages and the old 1NN records supply independent replay checks. Official-test accuracy is micro accuracy on the balanced 200-class split.

All 280 archived cosine 1NN scores and all 140 earlier MaxHerding prototype scores reproduced within 10⁻¹² percentage points. Across the four fixed acquisitions, global prototypes beat local prototypes in 48/56 clean comparisons (+0.63 pp) and 169/224 symmetric-noise comparisons (+0.37 pp). The corresponding results against 5NN were 56/56 (+2.94 pp) and 216/224 (+2.03 pp). The acquisition histories use one seed and nested budgets, so the counts are descriptive.

The earlier [Tiny native classifier protocol](../../prototype_maxherding_20261211/tiny_native.py) evaluated no MLP rows because its previous selection criterion did not advance any condition. This comparison explicitly measures every available condition. It reuses the pinned native 300-epoch, 512-feature, 200-class, seed-zero code and extends the budget loop to all fourteen checkpoints. It shares cached fits only when ordered image rows and observed labels match exactly. The new result directory is isolated from the original study.

Phoenix jobs 32916219 and 32916220 run the fixed readouts and the native array, respectively. Run `bash sync.sh && python3 report.py` here to refresh [measured counts](coverage.csv). Missing cells remain blank.
