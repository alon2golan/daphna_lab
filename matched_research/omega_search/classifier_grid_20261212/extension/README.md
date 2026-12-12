# Calibrated ProbCover at 1,500–2,000 labels

[Accuracy](accuracy.csv) extends the main BYOL and SimCLR tables by exactly six budgets on each of the ten label conditions. Each new batch continues from its own original 1,400-image selection on the archived 0.50 radius graph. The original 100–1,400 records stay in the main tables. All twenty shared 1,400-label endpoints matched the ordered image and annotation digests and reproduced both prototype and both nearest-neighbor percentages to within 10⁻¹² points.

The BYOL evaluation uses the eligible vectors in `cifar100_published_controls_45k_20261129/inputs`. SimCLR uses `cifar100_covsplit_20261208/simclr/npc_reference/inputs`. The `prototype_transfer_20261211` bank loader verifies the full original clean training vector against the official human-label release before any eligible-row indexing. Each classifier uses all selected observed labels and the original clean 10,000-image test labels. The human condition remains separate from every synthetic rate.

The shared [classifier definitions](../extra/README.md) also apply here. Only the six additional budgets are sent to the original 300-epoch evaluator. An absent MLP observation remains blank. The local report verifies the common prefix before merging the native records by annotation and membership digests. Collect results with `bash sync.sh && python3 report.py` from this folder.

| Bank | Purity | Selection and four readouts | Native MLP |
|---|---:|---:|---:|
| BYOL | 96.57% | 32915930 | 32915931 |
| SimCLR | 96.55% | 32915932 | 32915933 |
