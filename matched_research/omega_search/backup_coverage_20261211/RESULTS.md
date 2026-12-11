# Two-representative coverage did not pass

All 68 native fits completed. The candidate failed the prespecified clean or symmetric gate on all three banks. It beat the strongest of ordinary MaxHerding, classifier U-Herding, fixed ProbCover and calibrated ProbCover in 2 of the 68 MLP comparisons and 0 of the 48 symmetric cosine 1NN comparisons. Each entry below gives mean accuracy difference in percentage points and strict budget wins.

| Native MLP | Clean vs strongest | Symmetric vs strongest | Symmetric vs MaxHerding alone | Official CIFAR-100N vs strongest |
|---|---:|---:|---:|---:|
| CIFAR-100 BYOL | −3.60 (0/4) | −2.41 (0/16) | +0.18 (8/16) | −1.79 (0/4) |
| CIFAR-100 SimCLR | −1.72 (0/4) | −2.25 (0/16) | −1.01 (5/16) | −1.40 (0/4) |
| ImageNet50 BYOL | −1.90 (0/4) | −3.25 (2/16) | −2.34 (4/16) | — |

All three independent unit-weight replays recovered the original 100 ordered MaxHerding choices. Starting with the backup objective from the first image shared 48, 43 and 53 of those first 100 images on the three respective banks. The older BYOL experiment shared all 100 initial choices. Across its 15 native comparisons, its gain versus MaxHerding was +0.07 pp, with a 95% class-stratified paired test-image interval of [−0.21, +0.35]. [Verified historical comparison](prior.md)

The primary results use one acquisition pool and annotation realization per bank. [All absolute BYOL scores](byol/accuracy.csv) · [SimCLR](simclr/accuracy.csv) · [ImageNet50](imagenet50/accuracy.csv) · [Paired budgets](paired.csv) · [Condition means](summary.csv) · [Additional NPC, Weighted NPC and available released-U comparisons](published_context.csv) · [Frozen protocol](PROTOCOL.md)
