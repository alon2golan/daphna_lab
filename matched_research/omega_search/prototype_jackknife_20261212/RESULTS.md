# Prototype-deletion MaxHerding on full CIFAR-100 SimCLR

Both methods started with the original 100 MaxHerding images. Thereafter each ran its own complete acquisition to 1,400. Only the target weight changed. Jackknife counts how many individual label deletions change the target's predicted class. Its matched ablation weights the same class-prototype predictions by their top-two cosine margin. All 20 orders, 80 original 300-epoch classifier scores and 280 raw cosine 1NN scores are complete.

Each entry is strict wins / comparisons and mean accuracy gain in percentage points. The best-three reference is the highest of ordinary MaxHerding, classifier U-Herding and fixed ProbCover at each matched budget. The MLP budgets are 100, 400, 800 and 1,400. The 1NN evaluation covers all 14 budgets.

| Setting | Jackknife vs Max, MLP | Jackknife vs best three, MLP | Jackknife vs matched margin, MLP | Margin vs best three, MLP | Jackknife vs best three, 1NN |
|---|---:|---:|---:|---:|---:|
| Clean | 0/4, -2.78 | 0/4, -3.55 | 0/4, -2.97 | 1/4, -0.58 | 0/14, -4.49 |
| Symmetric 20–50% | 1/16, -2.28 | 0/16, -3.66 | 0/16, -2.39 | 2/16, -1.27 | 17/56, -0.84 |
| Asymmetric 20–50% | 2/16, -0.91 | 0/16, -3.23 | 2/16, -0.95 | 0/16, -2.28 | 0/56, -2.43 |
| CIFAR-100N | 0/4, -2.64 | 0/4, -3.69 | 0/4, -2.64 | 0/4, -1.05 | 0/14, -2.57 |

0/10 individual conditions cleared the native effect and matched-margin criteria. This candidate stops at the CIFAR screen.

The clean candidate retained 365 of the 1,400 original MaxHerding images. At 1,300 labels, 57.7% of clean targets received zero weight because deleting one labeled image never changed their prototype prediction. Ordinary MaxHerding already covered all 100 true classes by 400 labels. The jackknife set represented 98 at 400 and 99 at 1,400. These true classes were inspected only after acquisition. The four synthetic rates in each family have nested noise draws. All budgets share the official test images.

[Method and protocol](PROTOCOL.md) · [Paired budget scores](paired.csv) · [Original-classifier and 1NN summaries](regimes.csv) · [Order certificates](order_hashes.csv) · [Real-data brute-force checks](real_deletion_checks.csv)
