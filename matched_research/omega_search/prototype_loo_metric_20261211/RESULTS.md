# Choosing the covariance with noisy leave-one-out labels

The automatic choice generally tracked the stronger geometry. It gave no consistent advantage over a fixed choice. On the original four symmetric rates, against always using local covariance, the mean change was −0.34 points on CIFAR BYOL, +0.17 on CIFAR SimCLR and −0.10 on ImageNet50. Across both STL-10 draws the mean change was +0.20.

A stronger retrospective control picks a single covariance per bank, rate and draw using the full test curve. Across the two fresh core-dataset draws and all 14 budgets, leave-one-out trailed that control by 0.75 points on BYOL and 0.47 on ImageNet50, and led by 0.03 on SimCLR. The test curve only defines this retrospective reference. The actual choice used the available noisy training labels only. [Every decision, including ties](paired.csv) · [By condition](summary.csv) · [Rule](PROTOCOL.md)
