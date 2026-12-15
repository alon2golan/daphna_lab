# Does the remaining distance matter in ProbCover?

The [relative-gain study](RELATIVE_GAIN.md) found that dividing disagreement by the remaining Gaussian gap gave +0.81 pp over disagreement alone inside MaxHerding at symmetric 20–50% noise. Transfer this weight alone to the stronger [closer rule](NOISE_TRANSFER.md), leaving the binary ball, strict closer test, first 100 images and classifier unchanged. Use all five feature banks, 20 budgets, every synthetic condition, and the aligned official human vector on each CIFAR bank. Use the same references and 14-budget primary criterion. Advance only for cross-bank gains on the primary comparison.

At the start of each batch, let D_j be the 13-peer disagreement count and G_j = 1 − exp(−d_j²), where d_j is the normalized feature distance to the nearest labeled image. The main acquisition weight D_j/G_j favors disputed targets already close to a labeled image. Its motivation is that a close match inside a dense region may have the wrong label and can be replaced by very few candidates. The opposing control D_j G_j prioritizes disagreements with a distant representative. Targets at zero distance cannot be reached by a strictly closer center and receive zero weight. Round both variants to 5 decimal places before scoring. No choice per noise rate. Keep all observed labels.

## Result

With symmetric noise, dividing by the gap lost 0.95 pp against unweighted disagreement (67/280 wins). Multiplying lost 0.35 pp (96/280). The same normalization that improved a Gaussian objective failed in the binary selector. At 20–50% asymmetric noise multiplying gained just 0.12 pp over disagreement (130/280). Neither change is a better default. Against the strongest three on synthetic symmetric, synthetic asymmetric, fixed human and clean conditions respectively, dividing won 213/280 (+2.60), 106/280 (−0.43), 36/56 (+0.53) and 0/70 (−2.65). Multiplying won 238/280 (+3.20), 202/280 (+1.32), 48/56 (+1.26) and 6/70 (−1.45).

Run closer_gap.py byol simclr moco barlow imagenet50, then noise_report.py. The raw comparisons and all references use the same files documented in NOISE_TRANSFER.md.
