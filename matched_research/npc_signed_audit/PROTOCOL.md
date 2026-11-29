# Signed rechecks inside the released NPC pipeline

## Original Netta NPC on BYOL

1. Start with the entire 50,000-image CIFAR-100 training pool and zero noisy annotations. Use unit-normalized BYOL features for NPC acquisition. In the pinned configuration, $D_i=\{x:\|z_i-z_x\|_2<0.65\}$. Greedily select 100 new rows per round by maximizing $|D_i\setminus\bigcup_{j\in K\cup Q}D_j|$, where $K$ is the previous AUM-kept set and $Q$ holds the picks in the current round. Ties follow the released seeded selection.
2. LowBudgetAUM trains a 101-output linear detector for 40 epochs on raw BYOL, using the acquired noisy labels and $\lceil B/100\rceil$ randomly chosen unlabeled examples assigned a fake class. For each image, its AUM is the mean of the assigned-class logit minus its largest competing logit across training visits. Take the 80th percentile of the fake-class margins as threshold. Keep acquired examples with margins at or above it. The released pipeline runs NPC’s internal refresh and the outer filtering pass. The outer keep set supplies coverage centers for the next round.
3. Fit the released Framework 2 linear classifier for 500 epochs using cross-entropy on the outer kept rows. Evaluate on 10,000 held-out CIFAR-100 images. This configuration uses fixed radius and disables noise dropout. [Full baseline settings](../netta/PROTOCOL.md) · [Netta’s paper](https://arxiv.org/html/2504.04506v1)

## One shared audit insertion

Replay the original acquired rows, observed annotations and AUM scores from the complete released runs. For each checkpoint $B$ in 400, 800, 1,200, 1,600 and 2,000, each arm spends an additional $R=B/10$ clean rechecks. Verification uses canonical CIFAR-100 labels as perfect answers. Choose every request before reading any answer. The sole between-arm change is the request list.

| Arm | Which labels to recheck |
|---|---|
| Released AUM rank | The $R$ lowest archived final AUM margins. Break ties by acquisition order. |
| Signed audit rank | The $R$ highest signed scores below. Break ties by higher suspicion and then acquisition order. |

Use the archived 13-neighbor graph over the whole training bank to score signed audits. It supplies three-edge walk counts $w_{xi}$ from training point $x$ to an acquired label $i$. For each $i$, remove its votes to get the other labels’ vote shares $q_x^{-i}$. At $x=i$, take the top rival $r_i$ and set $m_i=q_i^{-i}(r_i)-q_i^{-i}(\tilde y_i)$. Move $i$’s observed votes to $r_i$ in a hypothetical prediction. If $c_x$ and $c'_{xi}$ are the winners before and after, compute

$$
S_i=\max(0,m_i)\sum_{x\notin L\, :\, w_{xi}>0,\;\sum_{j\ne i}w_{xj}>0}
    \left(q_x^{-i}(c'_{xi})-q_x^{-i}(c_x)\right).
$$

Apply the verified labels, then run the unmodified outer LowBudgetAUM filter from the same saved random state in both arms. Fit with the original classifier initialization, optimizer, 500-epoch schedule and restored sampling state. Rechecks may change which rows pass the common filter. Every checkpoint starts from its original unaudited trajectory, so rechecks are a one-time action at each evaluated budget. Here the graph scores requests. The original linear classifier makes the final test predictions.

The grid uses seeds 74–76 and lab clean, symmetric 30/40/50% and within-superclass cyclic 30/40/50% annotation pools. Three seeds share a fixed feature bank and held-out set. Budgets are nested within trajectories. Both audit arms have the same total query cost $B+B/10$. The stock NPC column uses its original $B$-query cost.

## Reproduce

Stage `audit_fit.py`, `run.slurm.sh`, and `active_audit_study/active_audit.py` in a fresh cluster directory under `source/`. Create `logs` and `results`. The launcher points to the pinned release, verified NPC snapshots and full-bank graph. First run the canary, which compares the zero-recheck model and prediction hashes to the original NPC fit and runs both recheck policies at symmetric 50%, seed 74 and budget 400. After it succeeds, dispatch the paired grid.

```sh
sbatch --time=00:20:00 --output="$work/logs/canary_%j.log" \
  "$work/source/run.slurm.sh" "$work" --canary
sbatch --array=0-20%16 --output="$work/logs/pairs_%A_%a.log" \
  "$work/source/run.slurm.sh" "$work"
```

`collect_audits.py` verifies the archived snapshots, canonical answers, exact budget and label replacements. It exports every paired score and every budget/noise mean. Use `PYTHONPATH=matched_research/netta:matched_research/npc_signed_audit:active_audit_study` from the repo root.
