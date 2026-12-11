# Netta’s NPC and Weighted NPC on fresh ImageNet50 noise draws

The original 500-epoch classifier ran at all 14 budgets on each of two annotation draws at each of four symmetric rates. Both methods started from an empty set and ran their own acquisition and AUM filtering. The alternative classifier used exactly the examples and observed labels that each fit retained. [Protocol](PROTOCOL.md)

| Acquisition and filter | Budgets and draws | Local prototype wins over own native classifier | Mean gain |
|---|---:|---:|---:|
| NPC | 112 | 111 wins, 1 tie | +5.31 pp |
| Weighted NPC | 112 | 112 wins | +7.55 pp |

At 1,400 labels and 50% noise, ordinary NPC kept 2 examples spanning 2 classes on the first draw and 17 spanning 11 classes on the second. Its native accuracies were 3.96% and 18.16%. The local prototype scored 3.96% and 19.00% on those same examples. Weighted NPC kept 183 and 496 respectively. Switching its classifier to the prototype raised accuracy from 55.28% to 65.64% and from 62.92% to 71.80%. This explains why ordinary NPC can lose badly end to end even when a classifier change improves its predictions.

[First draw](exports/2026121201) · [Second draw](exports/2026121202) · [Matched comparisons to MaxHerding and other selectors](../prototype_maxherding_20261211/confirmation/RESULTS.md)
