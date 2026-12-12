# Classifier leverage in released U-Herding

The primary ImageNet50 BYOL and CIFAR-100 SimCLR trajectories are scheduled. No candidate accuracy has been measured in the synced output yet.

The released U-Herding parent is the strongest of the eight original references at 30/56 ImageNet50 symmetric-noise checkpoints. Its mean against the strongest of the other seven is +0.045 percentage points.

On the archived original ImageNet50 model at 100 labels and 50% symmetric noise, the proposed hidden-feature weights redistributed 14.1% of total target mass and retained 1.9% of the original highest-weight decile across 1,024 sampled targets. This measures the change in weights. Test accuracy comes from the new trajectories. [Geometry on all four original histories](imagenet50/weight_geometry.csv)

[Protocol and formulas](PROTOCOL.md) · [Scheduler receipts](jobs.csv) · [Run and sync information](HANDOFF.md)
