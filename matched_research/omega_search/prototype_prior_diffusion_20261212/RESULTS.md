# One virtual prototype observation in graph diffusion

A class-specific prototype contributes the mass of one extra labeled image to the source of the unchanged Iscen diffusion classifier. Its weight is $1/(n_c+1)$. All results keep the MaxHerding labeled images, observed labels, graph and clean evaluation fixed. See [the protocol](PROTOCOL.md).

**Decision.** The preregistered global prior cannot pass in clean, symmetric or asymmetric conditions. In every individual setting a subset of the registered controls already rules it out.

## Independent SimCLR reconstruction

Each entry gives strict wins/comparisons and mean paired gain in percentage points. The four checkpoints have 100, 400, 800 and 1,400 labeled images. A stronger control is chosen separately at each checkpoint.

| Condition | Global prior vs original diffusion | vs previous external methods | vs all including published C&S |
|---|---:|---:|---:|
| clean | 2/4, -0.03 | 0/4, -1.78 | 0/4, -1.80 |
| sym20 | 2/4, +0.13 | 0/4, -1.12 | 0/4, -1.41 |
| sym30 | 3/4, +0.23 | 0/4, -0.95 | 0/4, -1.68 |
| sym40 | 3/4, +0.56 | 1/4, -0.33 | 0/4, -1.38 |
| sym50 | 4/4, +0.69 | 2/4, -0.33 | 0/4, -1.76 |
| symmetric | 12/16, +0.40 | 3/16, -0.68 | 0/16, -1.56 |
| asym20 | 3/4, +0.11 | 1/4, -0.65 | 0/4, -0.84 |
| asym30 | 3/4, +0.23 | 1/4, -0.45 | 0/4, -0.65 |
| asym40 | 3/4, +0.17 | 1/4, -0.22 | 0/4, -0.43 |
| asym50 | 1/4, -0.23 | 1/4, -0.97 | 0/4, -1.06 |
| asymmetric | 10/16, +0.07 | 4/16, -0.57 | 0/16, -0.74 |
| cifar100n | 2/4, +0.04 | 0/4, -0.93 | 0/4, -1.20 |

All-budget readouts cover the 14 checkpoints from 100 to 1,400. The genuine stock MLP references exist at the four checkpoints above. [Every control, ablation and setting](summary.csv) · [Paired cells](paired.csv).

## Original Phoenix banks

Each bank uses its original feature rows, selection order and archived noise draw. The symmetric column pools the four budgets and four separate rates. The external panel includes original methods, stronger native classifiers and both registered Correct & Smooth configurations applied to both heads. Both specified heads were tested on every bank.

| Bank | Global prior vs diffusion | Local prior vs diffusion | Global prior vs strongest external | Local prior vs strongest external |
|---|---:|---:|---:|---:|
| byol | 13/16, +0.59 | 13/16, +0.69 | 1/16, -1.17 | 2/16, -1.07 |
| simclr | 14/16, +0.62 | 15/16, +0.73 | 0/16, -1.90 | 1/16, -1.79 |
| imagenet50 | 14/16, +0.26 | 13/16, +0.61 | 0/16, -1.60 | 2/16, -1.25 |

The published-parameter C&S control with the frozen global prototype is strongest on original SimCLR. Compared with the previous per-budget ceiling including both standalone heads and diffusion, its symmetric-noise gains are below.

| Bank | Wins | Mean gain |
|---|---:|---:|
| byol | 1/16 | -0.90 pp |
| simclr | 13/16 | +0.60 pp |
| imagenet50 | 8/16 | +0.06 pp |

All 116 original-bank checkpoint records reproduced their archived diffusion accuracy within 0.0000 pp. [Original matched scores](original/accuracy.csv) · [Original summaries](original/summary.csv) · [Original exploratory protocol](ORIGINAL_PROTOCOL.md).

The graph-prior idea and diffusion of a general source precede this study. The one-observation count rule is the tested contribution. The positive result against standard diffusion alone does not establish superiority over the strongest classifiers. Independent synthetic noise comes from one fixed draw in the fresh bank. Budget checkpoints share labeled examples, so their win counts are descriptive. Clean official test images supplied scores only.
