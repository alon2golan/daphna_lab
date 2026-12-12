# Relative-density coverage results

A target receives its local reachability density divided by the mean local reachability density of its 13 nearest other training images. An image gets less influence when it is isolated relative to its own neighborhood. Each arm uses its original Gaussian gain or fixed-radius ball. All acquired labels train the original classifier.

Each entry gives strict wins, total paired checkpoints and mean test-accuracy gain in percentage points. The strongest reference is the best of MaxHerding, full-pool classifier U-Herding and fixed ProbCover at each budget. Sums across budgets share training and test examples.

## CIFAR-100 SimCLR, 45,000 eligible images

| Acquisition and evaluator | Labels | vs its own parent | vs strongest of three |
|---|---|---:|---:|
| Weighted MaxHerding, native MLP | clean | 3/4, +0.03 | 0/4, -0.75 |
| Weighted MaxHerding, native MLP | symmetric | 8/16, +0.02 | 3/16, -1.36 |
| Weighted MaxHerding, native MLP | asymmetric | 16/16, +0.77 | 0/16, -1.55 |
| Weighted MaxHerding, native MLP | CIFAR-100N | 2/4, +0.15 | 1/4, -0.89 |
| Weighted ProbCover, native MLP | clean | 3/4, +0.08 | 3/4, +0.08 |
| Weighted ProbCover, native MLP | symmetric | 5/16, -0.22 | 4/16, -0.25 |
| Weighted ProbCover, native MLP | asymmetric | 0/16, -1.11 | 0/16, -1.11 |
| Weighted ProbCover, native MLP | CIFAR-100N | 2/4, -0.15 | 0/4, -1.14 |
| Weighted MaxHerding, raw 1NN | clean | 8/14, +0.02 | 0/14, -1.22 |
| Weighted MaxHerding, raw 1NN | symmetric | 33/56, +0.08 | 1/56, -0.91 |
| Weighted MaxHerding, raw 1NN | asymmetric | 47/56, +0.36 | 3/56, -0.90 |
| Weighted MaxHerding, raw 1NN | CIFAR-100N | 10/14, +0.15 | 2/14, -0.51 |
| Weighted ProbCover, raw 1NN | clean | 4/14, -0.13 | 4/14, -0.13 |
| Weighted ProbCover, raw 1NN | symmetric | 35/56, +0.13 | 27/56, +0.00 |
| Weighted ProbCover, raw 1NN | asymmetric | 0/56, -0.86 | 0/56, -0.88 |
| Weighted ProbCover, raw 1NN | CIFAR-100N | 12/14, +0.22 | 8/14, +0.03 |

No condition met the predefined four-budget native rule.

At 1,400 labels, weighted MaxHerding shared 1,164 selections with MaxHerding. Weighted ProbCover shared 1,078 with ProbCover. The target weights' 1st and 99th percentiles were 0.764 and 1.021.

Among 250 images sampled in each weight decile, a target shared its true class with 50.2% of its 13 neighbors in the bottom decile and 75.6% in the top decile. This uses true labels only after every selection was frozen. [Decile counts](cifar/neighbor_purity.csv)

[Every paired comparison](cifar/paired.csv) · [Every condition and draw](cifar/summary.csv) · [Exact unit replay and design diagnostics](cifar/geometry.json)

## STL-10 SimCLR, 5,000 eligible images

| Acquisition and evaluator | Labels | vs its own parent | vs strongest of three |
|---|---|---:|---:|
| Weighted MaxHerding, native MLP | clean | 3/4, +0.37 | 0/4, -0.44 |
| Weighted MaxHerding, native MLP | symmetric | 8/32, -1.00 | 3/32, -3.26 |
| Weighted ProbCover, native MLP | clean | 1/4, +0.19 | 1/4, -0.80 |
| Weighted ProbCover, native MLP | symmetric | 10/32, -1.28 | 0/32, -4.59 |
| Weighted MaxHerding, raw 1NN | clean | 3/14, -0.16 | 0/14, -0.38 |
| Weighted MaxHerding, raw 1NN | symmetric | 15/112, -0.61 | 5/112, -1.59 |
| Weighted ProbCover, raw 1NN | clean | 9/14, +0.09 | 5/14, -0.07 |
| Weighted ProbCover, raw 1NN | symmetric | 39/112, -0.28 | 14/112, -1.10 |

No condition met the predefined four-budget native rule.

At 1,400 labels, weighted MaxHerding shared 1,140 selections with MaxHerding. Weighted ProbCover shared 810 with ProbCover. The target weights' 1st and 99th percentiles were 0.811 and 1.022.

Among 250 images sampled in each weight decile, a target shared its true class with 76.2% of its 13 neighbors in the bottom decile and 95.5% in the top decile. This uses true labels only after every selection was frozen. [Decile counts](stl/neighbor_purity.csv)

[Every paired comparison](stl/paired.csv) · [Every condition and draw](stl/summary.csv) · [Exact unit replay and design diagnostics](stl/geometry.json)

CIFAR has one previously established synthetic annotation draw per family. STL has two symmetric draws, which must pass separately. The local compute backend reproduces the same-bank original orders and clean 100-label classifier exactly. [Study design and original LOF paper](PROTOCOL.md)
