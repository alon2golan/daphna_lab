# Transfer ProbCover's total target vote into the exact MaxHerding sum

Use the pinned full Gaussian [MaxHerding](https://arxiv.org/abs/2407.12212) implementation. The idea uses a target multiplier as in [U-Herding](https://arxiv.org/abs/2412.20644) and counts from a [ProbCover](https://arxiv.org/abs/2205.11320) ball. This is an experimental combination. The specific acquisition prior has no established novelty claim.

## Frozen plan

Keep the full training pool, original bandwidth, kernel, per-image greedy update, first 100 MaxHerding selections, batches of 100, tie order, test classifier, seeds and annotation vectors fixed. Compute new weights only at the beginning of each batch. Reference implementations are the same Continuation engine as the previous full-pool runs, with weights 1 for MaxHerding, D for Disagreement, and D/(1−b) for Relative votes. Rerun those controls and match every one of their 2,000 selected indices in each bank on clean data. The other conditions must match their saved membership and annotation keys.

A target j already has coverage b_j = max over selected s of K_sj. The gain from choosing i is still the sum of omega_j [K_ij−b_j]_+ over all targets. Let S_j be the sum over available candidate images i of [K_ij−b_j]_+, recomputed once per batch. We want j to account for a chosen total amount T_j over all these possible next images. Choose

    omega_j = T_j / S_j   if S_j > 0, otherwise 0.

Then the sum of j's weighted contributions is exactly T_j. In the previous Relative votes rule only its largest possible gain is scaled to D_j. The new rule controls the total instead. For example, improvements 0.4, 0.2 and 0.1 imply S=0.7. If two centers are in reach, T=2, so the contributions are 8/7, 4/7 and 2/7. Nothing changes about which Gaussian edges are legal. Inside a batch the weights stay fixed and b_j is updated after each choice, so this identity refers only to the start of the batch.

Use the exact existing fixed ball for each bank. For an unlabeled target j, let d_j count all its ball members, m_j count those strictly closer to j than the current closest labeled image, and O_j indicate that the ball is still uncovered. D_j is the 13-neighbor disagreement from TWO_CHANCES.md. Methods are fixed across every bank and condition.

1. Ball share (clean primary). T_j = d_j O_j. Match the total number of ordinary ProbCover votes for each still-uncovered target.
2. Closer share. T_j = m_j. Permit covered targets to vote only in proportion to remaining closer options.
3. Disputed share (noisy primary). T_j = D_j m_j. Change only the factor applied to D from Relative votes.

No labels outside the current prefix, no filtering, no second annotations. Use the full 29 bank–condition pairs, original 20 budgets, and 14-budget main endpoint in CIFAR-100 BYOL, SimCLR and ImageNet50 BYOL. In each CIFAR bank use the original fixed human labels in addition to synthetic 20–50% symmetric and asymmetric and clean labels. Check all 50,000 clean targets against the features before subset indexing and use the original clean test labels. Freeze all orders before measuring either validation or test. Compare to each matched parent and the strongest per-budget reference family, with NPC and broader comparisons separately. A strong lead requires 12/14 and +0.5 pp in each applicable primary bank and rate. Advance methods meeting this threshold to a matched MLP check. No per-bank tuning. The earlier radius sweep and prior access to these tests make the results exploratory.

## Result

All three controls matched, with 174 locked histories in total (SHA-256 ebbaeefa804f121be939bdf059b9ecc2a55135a6b0ce4965d358ec47aba34760). The [full score table](ball_share_summary.csv) covers all 3,480 1NN checkpoints. Frequency and mean differences in points below compare each candidate to the strongest reference at each primary budget. One annotation draw per condition.

| Method | Clean | Symmetric 20–50% | Asymmetric 20–50% | CIFAR-100N |
|---|---:|---:|---:|---:|
| Ball share | 0/42 −3.39 | 1/168 −3.49 | 12/168 −3.10 | 0/28 −3.57 |
| Closer share | 0/42 −4.92 | 0/168 −5.11 | 0/168 −4.15 | 0/28 −4.03 |
| Disputed share | 0/42 −5.48 | 75/168 −0.95 | 33/168 −2.77 | 0/28 −2.74 |

Disputed share is useful **against MaxHerding alone** at symmetric noise (138/168, +2.15). It loses to Relative votes with the same disagreement term (13/168, −1.77). Matching total influence spreads the vote of a target among all improving candidates, including those outside the fixed ball. The measurements do not support this normalization. None advanced to the MLP check.

    for b in byol simclr imagenet50; do python ball_share.py "$b"; done
    python ball_share.py lock
    python ball_share_score.py
