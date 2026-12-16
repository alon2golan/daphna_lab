# CovHerding follow-ups on December 16

Open [coverherding ablation](http://127.0.0.1:18510/coverherding-ablation) → **Vote uncertainty** → **Vote follow-ups** → **Immediate timing**. Use **Accuracy vs. reference** to put the reference at zero, **Scorecard** for comparisons and **Pseudocode** for the [full steps](../../../vast_herding_dashboard_20261120/COVERHERDING_ABLATION.md). Open **Shortlist** for the noise result. The [main tab](http://127.0.0.1:18510/covherding) keeps its original nine variants and four references.

## Finding

**Immediate average overlap** is a clean, cosine 1NN candidate. It won 37 of 42 comparisons, averaging +0.73 accuracy points on the three primary banks. Gains over the immediate graph-only parent are much smaller, 27/42 and +0.13. The previous parent had more wins against the three families, 38/42 and +0.60. The current neural comparison uses a second ProbCover radius on BYOL. See [the radius control](vote_pc65.csv). Neither a classifier-independent advantage nor a SOTA claim is supported.

Cells show strict wins among 14 budgets, then the mean change in points including all ties and losses. Original families include the highest accuracy at each budget among MaxHerding, classifier-based full-pool U-Herding and the measured fixed ProbCover controls. For 1NN also include released U-Herding when measured. Extended adds AUM-filtered NPC evaluated by 1NN, six Fermat settings, and calibrated PC and TypiClust where measured. This does not test NPC with its native classifier.

| Clean data | 1NN vs. original families | 1NN vs. graph only | 1NN vs. extended | MLP vs. original families |
|---|---:|---:|---:|---:|
| CIFAR-100 BYOL | 10 +0.55 | 5 −0.03 | 7 +0.04 | 9 +0.18 |
| CIFAR-100 SimCLR | 14 +0.84 | 10 +0.18 | 12 +0.39 | 13 +0.81 |
| ImageNet50 BYOL | 13 +0.79 | 12 +0.23 | 13 +0.67 | 1 −0.91 |
| CIFAR-100 Barlow Twins | 11 +0.41 | 10 +0.15 | 9 +0.10 | — |
| CIFAR-100 MoCo | 6 +0.16 | 5 −0.08 | 1 −0.29 | — |

Across the first three rows the new clean 1NN result is 42/42 vs. MaxHerding (+3.28), 42/42 vs. classifier-based full-pool U-Herding (+3.98), 38/42 vs. fixed sweep PC (+0.87), 37/42 with NPC added (+0.66), and 32/42 vs. extended (+0.37). Taking the most favorable of seven PC radii per budget in addition to the three families gives 36/42 (+0.59). Only the graph-only parent isolates the overlap change at this timing. Results against original methods include the effect of the shared kernel.

The [paired 1NN intervals](vote_intervals.csv) on BYOL, SimCLR and ImageNet50 against the **full-pool** three-family comparison are [+0.24,+0.85], [+0.46,+1.31] and [+0.11,+1.47] points. Versus the direct graph-only control they are [−0.16,+0.12], [+0.06,+0.30] and [+0.07,+0.41]. These are 5,000 class-stratified resamples retaining all 14 predictions per test image. They condition on the measured reference choices and seed. They exclude effects of repeated method selection and label draws. The radii were informed by earlier sweeps. This is exploratory.

## Exact acquisition change

Start with the [immediate discount](IMMEDIATE_RESULTS.md). Unit raw feature x, its centered and renormalized version f, and unit spectral graph direction z use eligible training images only. For each target j and each selected i let a = zᵢᵀzⱼ, b = fᵢᵀfⱼ. Replace redundancy a² by (a²+b²)/2. This is the expected squared cosine if a fair coin selects the representation. The two views can disagree on whether similar examples are redundant.

1. Keep the directed 13-neighbor credit, graph agreement and three nested PC radii. CIFAR uses 0.600, 0.625 and 0.650. ImageNet50 uses 0.825, 0.850 and 0.875. Keep the exact same shared-credit matrix K as the parent.
2. Start with zero selected, coverage bⱼ=0 and count mⱼ=0. Choose the unused i maximizing Σⱼ [Kᵢⱼ−bⱼ]₊/(1+mⱼ).
3. Update bⱼ to max(bⱼ,Kᵢⱼ). Increase mⱼ by ((zᵢᵀzⱼ)²+(fᵢᵀfⱼ)²)/2. Repeat immediately. A pair of similarities 0.8 and 0.4 contributes 0.40, reducing weight from 1 to 1/1.40 instead of 1/1.64 for the graph-only control.
4. Receive labels every 100 choices. Use all of them for the exact same evaluation as each paired control. No label influences this order. The first image agrees with the parent. The first batch differs by 12 images on BYOL, 12 on SimCLR and 2 on ImageNet50.

The comparison with **Average overlap** holds the new formula fixed and updates the count after each batch instead. Immediate refresh won 21/42 (+0.07) against this control at clean 1NN. The immediate variant was chosen after the batch comparison and advanced to MLP after inspecting 1NN. See the [protocol](VOTE_OVERLAP.md).

## Noise sensitivity

On the original shared draw, immediate average overlap had 69/168 (−0.20) symmetric and 90/168 (+0.02) asymmetric wins against the original families at 20%, 30%, 40% and 50% across the three priority banks. On their two paired CIFAR-100N banks, 1NN was 16/28 (+0.23) and MLP was 5/28 (−0.48). Human annotations are the same official vector for all runs. The clean 50,000-row sequence and human digest are checked before selection of the eligible subset. Test labels remain clean.

The **nearest disagreement** rule did better under noise. It changes the [previous product](EVIDENCE_RESULTS.md) only where the closest raw labeled example disagrees with the winning feature vote, setting uncertainty there to one. On 1NN it won 123/168 (+0.70) for symmetric and 116/168 (+0.41) for asymmetric noise. SimCLR was 46/56 (+0.60) symmetric, ImageNet50 47/56 (+1.67), BYOL 30/56 (−0.16). On CIFAR-100N it was 27/28 (+1.02) vs. the three families. This result uses one draw per synthetic setting and has no synthetic MLP check. Earlier [closer disagreement](FRESH_GAP.md) remains relevant for noisy 1NN. No broad noisy win is established.

For BYOL, PC at 0.65 beat 0.60 by +2.08, +1.44, +3.01 and +2.49 points on the original symmetric draw. The corresponding differences on 200 paired draws average −0.12, +0.01, +0.00 and +0.11. On each draw we average all 14 budgets. For immediate average overlap, mean gains across those draws and rates were +0.41 BYOL, +0.55 SimCLR and +0.46 ImageNet50 against the strongest **expected fixed** PC or MaxHerding control per budget. See [draw results](vote_repeat.csv). This separate robustness check excludes adaptive orders including U-Herding and nearest disagreement. It cannot replace the paired reference comparison.

## Other pilot outcomes

All 13 variants on the three priority banks appear in the follow-up menu. The mean in the next table uses every clean 1NN checkpoint across these banks. A positive result can inherit the strength of the existing kernel. Scores against the direct parent and every original reference are in the [summary](vote_summary.csv), [immediate scores](vote_online_summary.csv), [additional encoders](vote_other_summary.csv) and [immediate neural results](vote_online_mlp_summary.csv).

| Comparison | Methods | Clean wins out of 42 and gain vs. originals |
|---|---|---|
| [Vote distances](VOTE_SPACE.md) | Local covariance, global covariance, nearest disagreement | 31 +0.47, 32 +0.49, 30 +0.54 |
| [Class counts](VOTE_COUNT.md) | Class means, smoothed means, leading class discount | 30 +0.53, 34 +0.63, 35 +0.58 |
| [Reliability](VOTE_RELIABILITY.md) | Vote agreement, nearest agreement, local agreement | 25 +0.42, 27 +0.48, 26 +0.39 |
| [Label-free overlap](VOTE_OVERLAP.md) | Features alone, joint, average | 28 +0.37, 26 +0.26, 36 +0.66 |
| Immediate timing | Immediate average | 37 +0.73 |

## Reproduction

Use the existing frozen inputs, pinned trainer, CPU environment and aligned annotation vectors in [the preceding study](EVIDENCE_RESULTS.md). Set VECLIB_MAXIMUM_THREADS, OPENBLAS_NUM_THREADS and OMP_NUM_THREADS to one. Run from this folder. The exports contain the ordered selections, membership keys, seed, annotation digests and per-budget measurements. The underlying feature banks and model checkpoints stay outside Git.

1. For each of vote_space.py, vote_count.py, vote_reliability.py and vote_overlap.py run with arguments byol simclr imagenet50 lock val_byol val_simclr val_imagenet50 rank. Review the locked shortlist before running each with score. Run vote_diagnostic.py for the same three banks.
2. Run vote_extension.py with byol simclr imagenet50 lock score and vote_reliability.py with syn_byol syn_simclr syn_imagenet50 syn_lock syn_score. Run vote_online.py with byol simclr imagenet50 lock, then with barlow moco lock_extra report_extra.
3. Run vote_radius.py for shards 0 2 and 1 2, then report. For (phase,method) equal to (space,conflict), (trust,keepnn) and (overlap,onlyf), use evidence_cpu.fit(bank,shard,total,phase,method) for the three primary banks, then evidence_cpu.report(phase,method). Use one shard on CIFAR and two on ImageNet50, indexed from zero. The first 100 are identical in these three variants. Run vote_report.py.
4. Run vote_online.py report and vote_online_cpu.py with the bank, shard and total as above. Every budget is refit. Run vote_online_cpu.py report. Run vote_repeat.py byol simclr imagenet50 combine, then evidence_interval.py follow. The fixed-order repeat has a separate set of 200 draws.
5. Run test_vote_follow.py and the dashboard test_vote_panel.py. The latter verifies plotted values, scorecards and the stricter two-radius BYOL control. Only measured results appear in the app.
