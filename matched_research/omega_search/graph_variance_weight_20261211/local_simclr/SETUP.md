# Local execution

Make an isolated Python 3.13 environment at /tmp/gv-local-simclr-20261211/venv with torch, torchvision, scipy, numpy, pandas, scikit-learn, yacs, tqdm, iopath, simplejson and opencv-python-headless. Launch run.sh from this folder after preparing its pinned inputs.

- Store the official CIFAR binary Python archive's train and test files in /tmp/gv-local-simclr-20261211/cifar-100-python/. The extractor checks both raw split MD5 hashes. [CIFAR dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
- Store the released SimCLR weights at /tmp/cov-simclr-cifar100.pth.tar. The extractor checks SHA-256 8bc7074fa2f224c0224db32eff379e4b27a1a716f324d3716beeeaa139ff7344. [Published checkpoint](https://drive.google.com/file/d/1huW-ChBVvKcx7t8HyDaWTQB5Li1Fht9x/view)
- Store the pinned human-label file as /tmp/gv-local-simclr-20261211/human.pt. The shared human_grid helper checks its SHA-256 and all original fine labels. [CIFAR-100N](https://raw.githubusercontent.com/UCSC-REAL/cifar-10-100n/49df7d8a69e355470c77c1c2f2424916325a394b/data/CIFAR-100_human.pt)
- Store the published selector as /tmp/gv-local-simclr-20261211/prob_cover.py. [Pinned ProbCover release](https://raw.githubusercontent.com/avihu111/TypiClust/4097a71c348f60492ab22be0c4c9da224e637af6/deep-al/pycls/al/prob_cover.py)

Native classifier and U-Herding code resolve via CIFAR_NATIVE_SOURCE, defaulting to the cifar100-herding-20261119/daphna_lab worktree in ~/.codex/worktrees. The five geometry acquisition histories and classifier state are cached only under /tmp. The CSVs in this folder hold aggregate outcomes and per-condition metadata.
