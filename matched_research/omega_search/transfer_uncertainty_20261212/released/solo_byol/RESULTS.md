# Independent solo-learn CIFAR-100 BYOL

Four independently acquired methods have 22/160 four-budget native MLP and 62/560 raw 1NN outcomes on this feature extraction. Each candidate comparison in the table requires every budget and condition of its row. The strongest three methods are recomputed at each checkpoint from the separately measured MaxHerding, full-pool U-Herding and ProbCover. [Protocol](PROTOCOL.md) · [Local source replay](literal_replay.json) · [Full 35,000-candidate replay](full_cold_replay.json).

| Native MLP, four budgets | vs released U margin | vs point confidence | vs neighbor confidence | vs strongest three | vs strongest eight |
|---|---:|---:|---:|---:|---:|
| clean | pending | pending | pending | pending | pending |
| symmetric | pending | pending | pending | pending | pending |
| asymmetric | pending | pending | pending | pending | pending |
| human | pending | pending | pending | pending | pending |

The full panel additionally requires original NPC and weighted NPC, released TypiClust and calibrated-radius ProbCover. [Per-cell differences](paired.csv) · [Measured candidate scores](accuracy.csv) · [Training-only mechanism check, separate from test outcomes](DIAGNOSTIC.md).
