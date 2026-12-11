# Four original CovHerding families at 100–1,400 labels

### Independent checks on the leading symmetric-noise findings

| Lead | Result on the new comparison |
|---|---|
| CIFAR-100 SimCLR radius weighting | At 20% symmetric noise the weakest of linear, exponential and log weighting averaged +0.45 points over the strongest of four references on the original four pilot budgets. A new 40k subpool and noise draw yielded +0.003. At 30%, 40% and 50% the new joint means were −0.59, −0.63 and −0.53. [Paired results](../simclr_curvature_confirmation_20261211/PROTOCOL.md) |
| Barlow Twins neighborhood voting | At 40% the two members jointly won 0/4 budgets on the first fresh draw and 3/4 on the second, against four references. At 50% they won 1/4 and 2/4. [Per-draw results](../barlow_symmetric_confirmation_20261211/EARLY_MLP.md) |
| ImageNet50 density votes | Density vote beat ProbCover at all 16 fresh comparisons at 100–400 labels. Against MaxHerding it went 1/4 at both 20% and 30% on one draw and 3/4 at both rates on the other. The geometry gate failed before testing fresh U-Herding. [Replication](../imagenet50_density_confirmation_20261211/RESULTS.md) |
| ImageNet50 local classifier margin | Changing the final 100 U-Herding selections at each budget beat the strongest of five references at 3/4 budgets at both 20% (+0.46) and 30% (+0.74). At 40% and 50% the corresponding means were −0.25 and −0.64. This is a shared-history intervention and missed the full-trajectory advancement rule. [All 20 interventions](../local_margin_20261211/paired.csv) |

Every cell uses the original MLP trained on every labeled image with seed 0. At each of 14 budgets subtract the highest accuracy of full-pool MaxHerding, classifier U-Herding and plain ProbCover. The archived distance cutoff is 0.65. A setting passes with at least 12 strict wins and at least 0.50 percentage points mean gain. Ties give zero wins. All 980 bank × method × condition curves for the original 20 methods have 14 matched budgets. CIFAR-100N uses its own fixed human label vector and has a separate row for each of the four CIFAR banks.

### Symmetric noise

| Bank and fixed variant | 20% | 30% | 40% | 50% |
|---|---:|---:|---:|---:|
| CIFAR-100 Barlow Twins · original hybrid, center bootstrap | 7/14, −0.23 | 11/14, +0.42 | **12/14, +2.09** | **12/14, +1.26** |
| CIFAR-100 Barlow Twins · original hybrid, neighbor bootstrap | 3/14, −0.52 | 4/14, −0.32 | **12/14, +1.61** | **12/14, +1.07** |
| CIFAR-100 SimCLR · radius, center bootstrap | **12/14, +0.72** | 8/14, +0.25 | 9/14, +0.38 | 6/14, +0.04 |

Requiring the two Barlow hybrid variants to win **at the same budget** gives 3/14 (−0.52 pp), 4/14 (−0.32), 12/14 (+1.58), and 12/14 (+1.01) as the symmetric noise rate goes from 20% to 50%. Each difference uses the lower accuracy of the two variants and the higher accuracy of the three references at that budget. On ImageNet50 the same two members jointly win 0, 0, 0 and 1 of 14, respectively. In the CovHerding MLP Scorecard, the control labeled “Variants that must win at the same budget” computes this comparison for any nominated family members.

On the discovery draw, the Barlow center-weighted method's selected images averaged 37.19% incorrect labels at 40% symmetric noise and 49.01% at 50% noise. The neighbor-weighted method averaged 37.55% and 49.25%. At each budget we also measured the realized label error of the best-accuracy reference. Relative to it the center-weighted method had 1.98 and 1.50 percentage points fewer incorrect labels, respectively. For the neighbor-weighted method, the differences were 1.62 and 1.26 points. These are unweighted averages over the 14 budgets. The audit used the true labels only after selection and verified membership and annotation hashes at all 280 Barlow checkpoints. A favorable corruption draw can contribute to this accuracy difference. The two new draws rerun label-dependent acquisition to measure how much of the gain repeats. [Paired training-label counts](barlow_label_mix.csv) · [Replication protocol](../barlow_symmetric_confirmation_20261211/PROTOCOL.md)

The two Barlow hybrid methods both pass at 40% and 50%. SimCLR radius center bootstrap also passes on fixed human labels (13/14, +1.24). No candidate passes at 30% symmetric noise on any bank. Among the three primary banks (CIFAR-100 BYOL, CIFAR-100 SimCLR and ImageNet50 BYOL), the SimCLR 20% result is the only passing symmetric case. These are findings from one classifier seed and one draw for each synthetic setting, across nested budgets.

### How far could within-family choice get?

For each bank, family and regime, choose a single variant in hindsight. Maximize passing settings, then total strict wins, then mean gain. Each variant must have complete curves at every noise rate in that regime. The resulting number is an optimistic ceiling. A nominated family must independently meet the criterion for every nominated variant in every claimed setting. A policy that could choose using the available training data needs its own prospective test.

| Family | Symmetric bank–rate cases passed out of 20 | Asymmetric bank–rate cases passed out of 20 | Clean banks passed out of 5 | Fixed human CIFAR banks passed out of 4 |
|---|---:|---:|---:|---:|
| Gaussian | 0 | 0 | 0 | 0 |
| Radius | 1 | 5 | 0 | 1 |
| Original hybrid | 2 | 1 | 0 | 0 |
| Kernel-weighted radius | 0 | 0 | 0 | 0 |

Each family has five variants. Across all five banks, zero variants pass every symmetric rate for any bank. The radius family's five asymmetric cases comprise Barlow 20% and 50%, CIFAR-100 BYOL 50%, and SimCLR 20% and 40%. Their ceiling uses a different variant per bank. New local-ball, density-vote and curvature experiments have a separate, potentially incomplete scorecard.

Run `python family_screen.py` to regenerate `family_conditions.csv` and `family_ceiling.csv` from the archived native accuracies.

### Could a different existing variant win at each budget?

Once all 2,744 new checkpoints were complete, we combined the 20 original variants with local-ball, density-vote, exponential and logarithmic weighting. The table counts budgets where **at least one of these 24** beat all three original references, even allowing the choice to use the test accuracy at each budget. This deliberately favorable calculation is an upper bound on any policy that switches among them. The comparison uses all 14 budgets, identical annotation vectors and the native MLP. It makes no claim that an acquisition rule can choose that member beforehand.

| Bank | Clean | Symmetric 20% | 30% | 40% | 50% |
|---|---:|---:|---:|---:|---:|
| CIFAR-100 BYOL | 10/14 | 9/14 | 8/14 | 8/14 | 11/14 |
| CIFAR-100 SimCLR | 14/14 | 13/14 | 12/14 | 12/14 | 12/14 |
| ImageNet50 BYOL | 1/14 | 8/14 | 8/14 | 6/14 | 9/14 |
| CIFAR-100 Barlow Twins | 10/14 | 12/14 | 12/14 | 13/14 | 14/14 |
| CIFAR-100 MoCo | 10/14 | 9/14 | 11/14 | 8/14 | 7/14 |

On SimCLR, linear, exponential and logarithmic weighting each cleared the prespecified criterion individually at symmetric 20%. Together they beat every reference at 11 of 14 budgets. At the higher three rates, zero of the 24 fixed variants cleared the criterion on SimCLR. On ImageNet50, even choosing retrospectively at each budget falls short of 12/14 in every column. A new acquisition component is necessary there to meet that criterion within this candidate set. The independent confirmations have separate protocols and use separate draws.
