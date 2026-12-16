# Shared votes with a scalar discount

Open [coverherding ablation](http://127.0.0.1:18510/coverherding-ablation) → **Shared votes + discount**. **Original radii → Scorecard** shows per-bank comparisons. **Components** isolates changing the weight alone. **Paper checks** includes the additional matched reference trajectories. **MLP check** uses the same labeled examples as 1NN. The Pseudocode view begins with the exact selection loop and an example.

## Finding

The candidate is a **clean-label, cosine 1NN** result. A single rule wins 40/42 on CIFAR-100 SimCLR, CIFAR-100 Barlow Twins and ImageNet50 BYOL (+0.81 percentage points), and 57/70 across the five banks (+0.52). The three strongest setups were identified after looking at the results. Full-pool BYOL and MoCo remain weak. The extra classifier check loses on average. A general state-of-the-art claim remains unsupported.

Use the historical fixed training balls, the 13 other peers and the same graph features as the original directed shared-vote selector. For a target j use the reciprocal of one plus the sum of squared graph similarities to all previously labeled images. With mutually orthogonal class directions, the weight is 1/(1+k) after k labels of that class. With real coordinates it is a continuous estimate. No annotations are used in the score. The selection changes at the second batch relative to unweighted sharing. Relative to ordinary ProbCover, both the credit matrix and the weight change.

The graph construction and [D-optimal design](https://pubmed.ncbi.nlm.nih.gov/19758863/) have prior art. [Leverage scores in active learning](https://proceedings.iclr.cc/paper_files/paper/2024/file/7f05193e5487287a890df7fbc3554427-Paper-Conference.pdf) are also established. The contribution being tested is the specific application of the scalar discount to the shared coverage objective. Novelty of this combination still needs an independent review. The exact leverage comparison is an interpretation and ablation of the weight. The 13-neighbor graph was fixed in earlier work.

### Paired scores

Each entry gives strict wins out of 14 paired checkpoints and mean change in accuracy points, including losses and ties. Use budgets 100 to 1,400 in increments of 100. The first 100 must tie within a kernel. Cosine 1NN curves continue through 2,000. The three reference families are [MaxHerding](https://arxiv.org/abs/2407.12212), classifier-based full-pool U-Herding, and [ProbCover](https://arxiv.org/abs/2205.11320). Take the strongest at each budget, including the original and stronger fixed PC settings for 1NN. For CPU MLP use both measured fixed PC settings. The historical ball radii are 0.600, 0.650, 0.650, 0.650 and 0.850 in the row order below. The added finer control uses 0.625 on MoCo and 0.825 on ImageNet50.

| Bank | 1NN vs. strongest three | Paired 95% interval | vs. unit shared votes | vs. extended controls | MLP vs. strongest three |
|---|---:|---:|---:|---:|---:|
| CIFAR-100 BYOL | 11/14 +0.25 | −0.04 to +0.55 | 10/14 +0.58 | 4/14 −0.26 | 8/14 −0.001 |
| CIFAR-100 SimCLR | 14/14 +0.73 | +0.37 to +1.09 | 8/14 +0.14 | 13/14 +0.25 | 10/14 +0.51 |
| CIFAR-100 Barlow Twins | 14/14 +0.92 | +0.58 to +1.26 | 12/14 +0.58 | 12/14 +0.62 | 5/14 +0.005 |
| CIFAR-100 MoCo v2+ | 6/14 −0.06 | −0.48 to +0.37 | 4/14 −0.15 | 1/14 −0.52 | 4/14 −0.15 |
| ImageNet50 BYOL | 12/14 +0.77 | +0.07 to +1.46 | 5/14 −0.24 | 12/14 +0.65 | 0/14 −1.08 |

* Individually the method beats MaxHerding on 70/70 (+2.92), full-pool U-Herding on 70/70 (+3.36) and same-radius PC on 69/70 (+0.98). The strongest PC comparison is more demanding. Adding Netta's NPC with retained labels and released U-Herding where available gives 51/70 (+0.45).
* The extended controls add six independent Fermat variants, and TypiClust and calibrated PC where measured. Published U-Herding, TypiClust and calibrated PC cover CIFAR BYOL, SimCLR and ImageNet50 BYOL. They are missing on Barlow and MoCo. The extended set gives 37/42 (+0.51) on the three strongest banks and 42/70 (+0.15) overall.
* Compared with unweighted sharing itself, the discount adds +0.18 across five banks (39/70) and +0.16 over the three strongest ones (25/42). In particular the underlying shared-vote selector already explains the ImageNet50 gains.
* The trained classifier gives 27/70 (−0.14). Under synthetic noise the clean candidate wins 157/280 (+0.09) symmetric and 181/280 (+0.43) asymmetric with 1NN. Under fixed human CIFAR-100N the same comparison wins 33/56 (+0.19) and 13/56 (−0.68) with MLP. Human labels never enter the synthetic summaries.

### Robustness and limitations

The [fixed validation-radius rule and pool checks](DIRECTION_REPEAT.md) keep the original 40/42 result on the three strongest setups in the full-pool validation-radius replay. On full-pool CIFAR BYOL the same replay drops to 6/14 (+0.06), MoCo reaches 10/14 (+0.18). If instead the finer test-sweep radius is applied to all arms, ImageNet50 drops to 8/14 (+0.29). These are sensitivity checks. The validation labels are additional supervision and earlier test sweeps preclude an untouched test claim.

Averaging the paired differences across five overlapping 80% subsets before counting budget wins, the candidate beats the stronger of both PC settings in 14/14 budgets on BYOL (+0.40), SimCLR (+0.96) and Barlow (+0.66), in 13/14 on ImageNet50 (+1.05) and 11/14 on MoCo (+0.16). Only the PC settings and unweighted shared votes have paired smaller-pool comparisons. No full-pool reference is mixed into these results.

The intervals resample test images within classes 5,000 times. Each image contributes all 14 budget results together. They condition on the actual selections and the observed winning reference at each checkpoint. They do not adjust for the search across many methods or for changes in training pools, seeds and fixed radii. No independence assumption across budgets is used.

### Mechanism

[Matched kernel tests](DIRECTION_PARTS.md) show a +0.06 pp effect on plain MaxHerding (20/42) and +0.07 on plain ProbCover (36/70). The same scalar discount gains +0.24 on the shared votes without the agreement multiplier (39/70). That simpler kernel still beats the three reference families at 40/42 on the three strongest banks and 57/70 overall (+0.45). The [simplifications without graph coordinates](DIRECTION_LOCAL.md) win only 35/70 (+0.05) by ball count, 34/70 (−0.01) by mean count and 33/70 (−0.05) by total credit. The clean benefit depends on shared votes and a suitable estimate of which directions are represented.

### Reproduction

Run from this directory with the same pinned caches as the [five-bank study](GRID.md). Use the lab CPU environment for model fits. In every case the original full clean training vector is checked before indexing the fixed human vector, and the test targets are the original clean labels.

1. Run direction.py with byol simclr moco barlow imagenet50, direction_anchor.py with moco imagenet50, then direction_report.py. These reproduce [the original hypothesis and the follow-up](DIRECTION.md).
2. Run direction_repeat.py with validation byol simclr moco barlow imagenet50, then direction_summary.py pool and direction_interval.py. The ImageNet50 initial PC history is the original selector history matching the saved row digests. The long-grid cache has a different radius.
3. Run direction_cpu.py BANK anchor on each bank and direction_cpu.py BANK fine on MoCo and ImageNet50. Run direction_summary.py mlp after 336 new fits. This produces 1,134 matched 1NN/MLP rows by joining previously verified controls and common radii. Where the radius agrees the two radius views reuse the same trajectory.
4. Run direction_parts.py and direction_local.py in order, each with byol simclr moco barlow imagenet50 report. The first script checks all 2,000 Gaussian choices on the three banks with complete kernel caches. The second checks the shared kernel and its scalar control before accepting simplifications.
5. The five selected-order archives for direction_papers.py are pinned in PINS. They live under the project's prototype_paper_controls_20261211/BANK/orders/clean folder on Phoenix. It also uses the pre-existing paired BYOL TypiClust table. The original cross-check covers 476 selection records, then all available noise conditions are evaluated. The small archive of selection indices is direction_paper_orders.npz.
6. Run test_direction.py and the dashboard's test_direction_panel.py. Streamlit reads the verified reports only.
