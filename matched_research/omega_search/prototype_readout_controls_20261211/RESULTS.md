# Same-label classifier controls

Each cell gives the mean accuracy gain of the local prototype over a control and the number of strict wins across 56 paired symmetric-noise checkpoints, covering 100–1,400 labels at 20%, 30%, 40% and 50% noise. Every pair matched dataset, assessment set, exact labeled image order, observed labels, budget, seed and annotation checksum.

| Dataset and features | Centered angular prototype | Hu et al. PT+NCM | Wu et al. weighted kNN |
|---|---:|---:|---:|
| CIFAR-100 BYOL | +2.57, 56/56 | +6.25, 56/56 | +13.94, 56/56 |
| CIFAR-100 SimCLR | +1.44, 56/56 | +4.03, 56/56 | +7.31, 56/56 |
| ImageNet50 BYOL | +3.36, 56/56 | +7.71, 56/56 | +12.39, 56/56 |
| Tiny ImageNet BYOL | +0.53, 56/56 | +0.70, 56/56 | +0.91, 55/56 |

All use original raw MaxHerding acquisitions. These comparisons measure classification on identical labeled sets. The acquisition and classifier combinations from other papers appear in the broader scorecard. [Exact settings and original publications](PROTOCOL.md) · [CIFAR-100 BYOL](byol/accuracy.csv) · [CIFAR-100 SimCLR](simclr/accuracy.csv) · [ImageNet50](imagenet50/accuracy.csv) · [Tiny ImageNet](tinyimagenet/accuracy.csv)
