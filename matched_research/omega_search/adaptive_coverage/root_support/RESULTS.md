# The square root helps the vote-discounted weight on the original noisy grid

The two candidate arms finished 400 native neural fits and 400 separate cosine 1NN checkpoints. At a target j the vote-discounted rule sums q raised to the local lead in purchased votes over j’s neighbors. The new weight takes the square root of that sum. The transform compresses a 16-to-1 difference in neighborhood support into 4-to-1. Relative to the same vote sum before the transform, the neural gain was +0.836 pp (138/170). Taking the square root of the simpler uncovered count instead lost 0.470 pp to raw H (49/170 wins).

| Native accuracy gain from square-root vote weighting | vs raw vote | vs unit MaxHerding | vs lab U-Herding | vs old 1+u | vs released U | vs plain ProbCover |
|---|---:|---:|---:|---:|---:|---:|
| Symmetric 50% | +2.06 (17/17) | +2.03 (17/17) | +2.07 (17/17) | +2.02 (17/17) | +4.96 (17/17) | +0.76 (14/17) |
| Asymmetric 50% | +0.95 (16/17) | +0.87 (14/17) | +1.23 (15/17) | +0.72 (14/17) | +0.64 (13/17) | −0.53 (4/17) |
| Fixed human CIFAR-100N | +1.28 (16/17) | +1.23 (15/17) | +0.49 (11/17) | +0.78 (14/17) | +2.41 (17/17) | +1.35 (14/17) |
| All ten settings | +0.84 (138/170) | +1.08 (134/170) | +0.65 (109/170) | +0.70 (116/170) | +1.46 (133/170) | −0.53 (50/170) |

Both 50% noise settings exceeded +0.5 pp and 14/17 wins individually against raw vote, unit Max, fixed-bandwidth U and old 1+u. At symmetric 50%, asymmetric 50% and human labels respectively, the candidate gained +0.34, −0.24 and +0.75 against plain H. On clean it trailed lab U by 0.07 pp. With cosine 1NN the same transformation lost 0.52 pp to raw vote and 3.13 pp to plain ProbCover, averaged over ten conditions. The original grid uses one realized annotation vector per condition. [Full paired table](summary.csv) · [All native observations](accuracy.csv) · [Formulas and study design](PROTOCOL.md)

On the same all-label native head, square-root votes gained +1.07 pp versus base JS (132/170), +1.09 versus broadcast JS (134/170), and +1.74 versus released TypiClust (150/170). Genuine NPC and Weighted NPC acquisitions led square-root votes by 0.61 and 0.83 points. On fixed human labels the square-root method gained +1.05 and +0.69 over those two acquisition histories. All of these use the common all-purchased-label 300-epoch evaluator. The separate released NPC end-to-end comparison uses its own AUM filter and prediction head. [All contextual results](summary.csv) · [NPC evaluation protocol](../published_npc/README.md) · [TypiClust source and protocol](../partition/published_typiclust/README.md)
