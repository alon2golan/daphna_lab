# Random CIFAR-100 through 25,000 labels

Use the existing Phoenix projects alongside this directory. From this directory on Phoenix, run
`bash launch.sh panel itai mlp supervised`. The job ID files prevent duplicate array submissions.
The initial arrays were 33016064, 33016065, 33016066 and 33016110, respectively.

The 51 budgets extend the original 36 by 1,000 labels at a time. Each uses the same seed-zero
prefix of 45,000 eligible images. The original BYOL bank and human fine labels are checked
in `neighbour_10000_20261215/common.py` before indexing. Both annotation conditions use
the original clean test set. All overlapping Local, Global and 1NN scores reproduced the prior
values. VAST reuses the 72 existing scores. New scores use the existing protected graph and student.
MLP trains on frozen BYOL features. Supervised ResNet-18 uses raw images and starts from scratch
each time. It uses random crops, horizontal flips, batches of 128, SGD with momentum 0.9, weight
decay 0.0005, cosine decay from 0.1 for 200 epochs, and validation every fifth epoch. The
5,000 clean validation images used for model selection are outside the labeled training budget.

The dashboard uses the two panel CSVs combined as classifier_random25.csv. With the lab SSH
socket active, viewing Random refreshes verified training scores every three minutes.
To refresh from the repository root with the dashboard Python environment, run
`python -c 'from vast_herding_dashboard_20261120 import random25 as r; print(r.pull())'`.
The generated CSV is a snapshot. Empty entries are pending.
