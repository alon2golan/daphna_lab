# Margin when two predictors must agree

The empirical gap is between classifiers. On clean data the previous 1NN selector wins even on ImageNet50, where the trained classifier consistently loses. The archived feature multiplier improved the trained classifier. Ask whether two familiar predictors can jointly direct acquisition. This builds on the existing, training-only calibrated acquisition model in the lab's full-pool [U-Herding implementation](https://openreview.net/pdf/0b53a1002679bae2e0fe9413650fffef50d01b4d.pdf), [generalized coverage](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/11051.pdf), and our earlier [vote disagreement](VOTE_RESULTS.md). The latter used feature votes and the batch discount. An earlier [anchor regret](../anchor_regret_20261211/PROTOCOL.md) used an additive uncapped term in full-pool U-Herding. This is an exploratory combination. No priority claim.

Freeze two arms on the same immediate shared-vote kernel and eligibility, with squared graph support, the same first 100 and 100 labels per batch, same splits, calibrated network, evaluation and tie breaking. All labels are ordinary observations. Keep every label. No training ground truth, test observations, noise rate or outside validation labels enter selection. All CIFAR banks use both clean labels and verified official CIFAR-100N, with the full vector checked before indexing the eligible split. ImageNet50 uses clean labels. All tests use original clean targets.

1. Calibrated margin. Let p1 and p2 be the two largest calibrated probabilities on a training target. Multiply the immediate coverage weight by u = 1 − p1 + p2. The change relative to Immediate product is the source of uncertainty. Compute the margin using the pinned exact U-Herding training and temperature routine on CPU. It uses only 80% of the selected examples for fitting and the other 20% for validation and temperature.
2. Consensus margin. Multiply the same immediate weight by 1 − (p1 − p2) I[a=c1], where a is the observed class of the nearest labeled example and c1 is the classifier winner. Only override the multiplier to one on disagreement. The signed class advantage of a is p(a) − max over the remaining classes. Its positive part is exactly the top-two gap when the predictors agree, zero otherwise. Thus the discount requires both confidence and agreement. Every selection updates the graph discount. Only completed batches change u.

Primary comparison is clean in 100-label steps over 100–1,400 on CIFAR-100 BYOL and SimCLR, and ImageNet50 BYOL. Save acquisitions through 2,000 for 1NN. Lock and test both arms. Check all 14 budgets under the unchanged 300-epoch MLP for both, on clean and human labels. Visibility of this test set in past studies means all results are exploratory. Compare to Immediate discount, Immediate product, each paper reference and the strongest three families at every budget. Take the best measured PC radii and include released U when measured on 1NN. Check NPC separately and report the increment over calibrated margin, even if negative. Aim for 12 strict wins per 14 and at least +0.50 points per bank, separately per classifier. No choice per bank or budget. First screen can stop on the two primary 1NN and neural checks if there is no advantage. Do not conflate a local CPU probe with a rerun of the original GPU selector.

## Additional paper reference

Before scoring the candidate paths, the archived paired_margin histories of the released adaptive-bandwidth, sampled-candidate U-Herding implementation were found to match all 70 ordered labeled-set digests for the clean and fixed human settings, including the original control on ImageNet50. Use these exact histories and rerun the comparison CPU MLP. Include both U-Herding versions in the strongest-three comparison for this study, separately from historical scorecards. This is a new trained-head control on established trajectories, not fresh noise draws. A different archive labeled released_uherding_clean_0 in the augmentation study matched only the first batch on SimCLR and is excluded.

## Matched results

Open [coverherding ablation](http://127.0.0.1:18510/coverherding-ablation) → **Calibrated margin → Scorecard**. Compare the same labeled sets with 1NN and the 300-epoch CPU MLP. Count strict wins over the strongest reference at each budget under the same classifier. Include MaxHerding, both U-Herding implementations and the earlier and sweep-selected ProbCover radii. The joint column requires two positive differences at the same budget on the same feature bank. Values in parentheses are mean accuracy differences in percentage points, including losses. Each line uses one seed and nested 100-label steps. These are descriptive counts.

| Clean rule | 1NN | MLP | Joint |
|---|---|---|---|
| Consensus margin | 32/42 (+0.39) | 25/42 (+0.31) | 22/42 |
| Feature votes with discount | 34/42 (+0.58) | 22/42 (+0.11) | 21/42 |
| Immediate product | 38/42 (+0.59) | 21/42 (+0.11) | 20/42 |
| Positive square | 39/42 (+0.61) | 19/42 (−0.33) | 19/42 |

| Consensus margin | 1NN | MLP | Changed images vs calibrated at 1,400 |
|---|---|---|---|
| CIFAR-100 BYOL clean | 9/14 (+0.15) | 9/14 (+0.28) | 290 |
| CIFAR-100 SimCLR clean | 13/14 (+0.68) | 12/14 (+0.94) | 199 |
| ImageNet50 BYOL clean | 10/14 (+0.35) | 4/14 (−0.28) | 446 |
| CIFAR-100N BYOL human | 13/14 (+0.68) | 2/14 (−0.43) | 177 |
| CIFAR-100N SimCLR human | 7/14 (+0.06) | 5/14 (−0.17) | 143 |

On clean data, requiring agreement improves the calibrated rule by +0.17 with 1NN and +0.10 with MLP. Relative to Immediate product, it loses 0.20 with 1NN and gains 0.20 with MLP. On the fixed human labels it loses 0.11 with 1NN and 0.09 with MLP to the calibrated rule. Stop the synthetic expansion of these arms. Only the clean SimCLR comparison clears the study threshold under both heads. The 20-rule comparison is retrospective.

The published U-Herding control materially changes the clean MLP verdict. Immediate product falls from 27 to 21 wins and Consensus margin from 31 to 25. Earlier studies' historical MLP comparisons remain in their original panels. Use this audit for the common 14 budgets. The added MLP control compares selectors under a shared readout. There is no claim of replicating each paper's absolute accuracy.

## Reproduce

Use the pinned feature files, archived orders and training environment described in [the timing study](SUPPORTED_VOTES.md). The original paired U trajectories are under ../transfer_uncertainty_20261212/released/{bank}/evaluation/orders/{condition}/paired_margin.npz. The local probe cache is expendable. The plot and the test of its reference calculations only require the published tables.

    export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    for b in byol simclr imagenet50
    do
        python consensus.py "$b" clean
        if [ "$b" != imagenet50 ]
        then
            python consensus.py "$b" cifar100n
        fi
    done
    python consensus.py lock
    python consensus_score.py score
    for b in byol simclr imagenet50
    do
        python consensus_cpu.py "$b" calibrated 0 1
        python consensus_cpu.py "$b" consensus 0 1
        python consensus_cpu.py "$b" published 0 2
        python consensus_cpu.py "$b" published 1 2
    done
    python consensus_cpu.py report
    python consensus_score.py neural
    python test_consensus.py
    python ../../../vast_herding_dashboard_20261120/test_consensus_panel.py

Locked trajectory table SHA-256 is 793492d4504b17e339bfeb2bbbcfa3df7a0f234b3af912caed722e811fb0b8a6. All 190 acquisition prefixes were checked. The 210 neural fits join on bank, noise, budget, seed, annotation hash, method and exact labeled history. The retrospective comparison contains 1,750 matched pairs across 25 trajectories, including five reference trajectories, plus the additional BYOL radius. CIFAR-100N uses the fixed human vector fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319.
