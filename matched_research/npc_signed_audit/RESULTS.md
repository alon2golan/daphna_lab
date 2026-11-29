# Signed rechecks beat AUM rechecks inside released NPC

Signed auditing gained **+2.25 percentage points** relative to the AUM ranking at the same expert recheck cost. It won **all 30 noisy budget/noise means** and **all 90 paired noisy fits**. All 15 clean pairs tied. Each arm spent $B/10$ rechecks after the same official NPC acquisition, reran the released LowBudgetAUM filter, and fit the released 500-epoch linear classifier. The exact zero-recheck replay reproduced the archived classifier and test prediction hashes.

| Annotation type | 400 | 800 | 1,200 | 1,600 | 2,000 | Mean |
|---|---:|---:|---:|---:|---:|---:|
| Clean | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Symmetric 30% | +2.36 | +2.51 | +1.33 | +0.81 | +0.29 | +1.46 |
| Symmetric 40% | +3.41 | +3.31 | +1.59 | +1.62 | +0.93 | +2.17 |
| Symmetric 50% | +3.89 | +4.48 | +2.83 | +2.41 | +1.77 | +3.08 |
| Cyclic 30% | +1.02 | +1.32 | +2.03 | +1.98 | +1.20 | +1.51 |
| Cyclic 40% | +1.77 | +1.53 | +2.94 | +2.51 | +2.35 | +2.22 |
| Cyclic 50% | +2.52 | +3.02 | +2.77 | +3.65 | +3.24 | +3.04 |

Values are signed minus AUM test accuracy in percentage points, averaged across three paired seeds per setting. At 800 labels with 50% symmetric noise, **40.73% → 45.21%**. At 1,600 labels with 50% cyclic noise, **29.56% → 33.20%**. Across the five budgets and three rates, gains averaged **+2.24 pp symmetric** and **+2.26 pp cyclic**. [Setting means](../results/npc_signed_audit/by_setting.csv) · [All 105 pairs](../results/npc_signed_audit/per_seed.csv)

In 82 of 90 noisy pairs, signed auditing corrected fewer labels and achieved higher accuracy. About 21 more rechecked labels per noisy fit passed the common final filter under signed auditing. This count includes labels that the clean recheck confirmed. Both rankings ran before reading the verified answers. Results cover one frozen CIFAR-100 BYOL bank with simulated perfect rechecks, synthetic label noise, three seeds and nested budgets. [Full protocol](PROTOCOL.md)

The canary and all 21 cases completed in Slurm jobs `32705561` and `32705571`. Results are available under **NPC rechecks** in [Streamlit](http://127.0.0.1:18530). Choose a noise setting and budget for per-seed accuracy, correction counts, and retained training sizes. [Provenance](../results/npc_signed_audit/provenance.json)
