# NPC local prototype class support

All 238 kept-only prediction hashes matched the prior experiment. The one-rejected-mean classifier passed zero of 17 bank-by-condition comparisons to the per-budget strongest reference including kept-only, all-observations and fallback-only local prototypes.

On ImageNet50 with 50% symmetric label noise, the pooled mean beat kept-only at 14/14 budgets (+25.42 pp mean) and fallback-only at 14/14 (+1.47 pp). Using all observed images separately beat the pooled mean at every budget (+1.35 pp). At 1,400 labels, AUM kept 24 images across 13 of the 50 observed classes. Restoring the other 37 yielded 52.16% with fallback and 53.80% with the pooled mean. All observations reached 55.28%. Kept-only accuracy was 23.40%.

On both CIFAR banks the original-paper comparison can favor the proposed readout while the matched controls explain the gain. For example, CIFAR100 SimCLR clean gained 1.55 pp over the strongest available original control (13/14 wins) and lost 0.12 pp to the strongest including the simpler local rules (3/14 wins). Fixed human labels gained 2.73 pp versus the original controls (14/14), with a 0.13 pp deficit to the stronger matched comparison (7/14). These are single-seed paired results.
