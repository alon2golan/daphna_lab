# Fresh 40% asymmetric neural curves for uncovered support

Keep the original 45k BYOL candidate pool and evaluate two independently generated asymmetrically noisy annotation vectors with the original 300-epoch classifier at seed zero. MaxHerding and H depend only on geometry. U-Herding and 1+u each reacquire examples using that draw's own purchased labels. The 17 checkpoints span 400–2,000 labels.

| Fresh draw | H vs MaxHerding | H vs lab U-Herding | H vs 1+u | Wins over all three at once |
|---|---:|---:|---:|---:|
| 20261231 | +1.44 pp, 17/17 | +2.06 pp, 17/17 | +1.94 pp, 17/17 | 17/17 |
| 20270101 | +0.65 pp, 13/17 | +1.15 pp, 16/17 | +1.02 pp, 15/17 | 12/17 |

Every mean gain exceeded 0.50 pp on both draws. The second draw missed the 14/17 win criterion against MaxHerding by one budget. These draws support a positive average effect in this setting with variable budget-by-budget consistency. In a separate five-budget, seed-101 neural grid across all ten conditions, H averaged +0.70 vs MaxHerding, +0.26 vs U-Herding and +0.60 vs 1+u. In that grid H lost to all three at asymmetric 50% on average. [All H measurements](accuracy.csv) · [Full-budget controls](../../backup_consensus/asym40_validation/accuracy.csv) · [Five-budget controls](../density/confirmation/accuracy.csv).
