# Reproduce the paired NPC trials

The pinned NPC source, BYOL adapter, noise recipe and training hyperparameters are in [the reference protocol](../netta/PROTOCOL.md). [Study decisions](PROTOCOL.md) records the two confirmation grids. Each arm receives the same full noisy annotation pool for a given condition and seed. Final-predictor comparisons reuse the exact same acquired images and AUM masks. Acquisition comparisons reconstruct their own trajectories.

## Cluster records

The experiment roots are under `/cs/labs/daphna/tomn/projects/` on Phoenix. `cifar_matched_npc_20261127` holds the frozen feature bank and pinned release. `cifar_npc_cap_exact_20261128/results/geometry.npz` holds the train-to-train and held-out-to-train neighbor indices. These large inputs and the fitted checkpoints stay in the lab archive. The repo contains paired measurements and verification hashes.

| Grid | Experiment root | Slurm array | Output |
|---|---|---|---|
| 77–79, reference acquisition | cifar_npc_local_evidence_20261129 | 32708076 | runs |
| 71, three linear-transform pilots | cifar_npc_local_evidence_20261129 | 32708281 | fits_geo |
| 77–79, identity/global/local linear fits | cifar_npc_local_evidence_20261129 | 32708325 | fits_geo |
| 77–79, inverse-degree acquisition | cifar_npc_local_evidence_20261129 | 32708598 | credit |
| 77–79, released Weighted NPC | cifar_npc_local_evidence_20261129 | 32708599 | weighted |
| 80–82, released NPC | cifar_npc_supported_20261129 | 32708812 | runs |
| 71, positive-degree acquisition pilot | cifar_npc_supported_20261129 | 32708813 | support |
| 80–82, released Weighted NPC at 100–400 | cifar_npc_supported_20261129 | 32709010 | weighted_low |
| 77–79, positive-degree acquisition | cifar_npc_degree_20261129 | 32709442 | support |

A submission with the earlier inverse-degree-only runner (32709418) rejected the positive-degree option during argument parsing. The corrected array used the same executable as the seed-71 pilot. Only the corrected array contributes scores.

The shell scripts beside this file use the cluster environment. Array indices 0–20 enumerate seven conditions inside each of three seeds. `fresh.sh` takes an experiment root and first seed. `acquisition.sh` also takes an arm. `geo_fit.sh` takes output root, reference root and first seed. `low_weighted.sh` takes the low-budget output root. To replay on the cluster, copy the corresponding Python entry points to a new output root. Leave the archived roots intact.

## Rebuild the tables

Run these commands from this directory in an environment with Python, NumPy and pandas. Set `BROAD` and `LOW` to the above experiment roots or copies of their run directories. Set `DEGREE` to the positive-degree experiment root. Set `INPUTS` to the release’s inputs directory and `GRAPH` to geometry.npz. Set `OUT` to an empty result directory.

```sh
python score.py "$BROAD/runs" "$INPUTS" "$OUT/broad.csv" --graph "$GRAPH" --seeds 77 78 79
python power_ncm.py "$BROAD" "$INPUTS" "$OUT/pt_broad.csv" --grid broad
python check_readouts.py "$BROAD" "$INPUTS" "$OUT/nn_precision.csv"
python weighted_transfer.py "$BROAD" "$INPUTS" "$GRAPH" "$OUT/weighted.csv"
python collect.py "$BROAD" "$OUT/broad.csv" "$OUT/pt_broad.csv" "$OUT/weighted.csv" "$OUT/npc_paired_trials.csv" "$OUT/official_proofs.csv" --support-archive "$DEGREE"

python low_score.py "$LOW" "$INPUTS" "$GRAPH" "$OUT/low.csv"
python check_formula.py "$LOW" "$INPUTS" "$GRAPH" "$OUT/low.csv"
python power_ncm.py "$LOW" "$INPUTS" "$OUT/pt_low.csv" --grid low
python publish_low.py "$OUT/low.csv" "$OUT/pt_low.csv" "$OUT/npc_low_budget.csv"
python check_annotations.py "$INPUTS" "$BROAD" "$LOW" "$OUT/annotation_proofs.csv" --support-archive "$DEGREE"
```

The broad collector verifies the upstream revision, frozen bank, acquisition snapshot checksums and the identity replay of each official model and prediction. The low-budget scorer reconstructs each 100-image round from the release’s ordered acquisitions and per-round AUM masks, checks every prefix against the 400-label snapshot, and checks the final mask and accuracy. A separate float64 implementation of the written prototype equations reproduced all 84 low-budget prediction hashes. Cosine 1NN reproduced all 105 broad prediction hashes in both float32 and float64. Archived NPC and raw-six-hop accuracies reproduced on all 105 development cases. The separate published inductive PT+NCM comparator was added after the broad study.

The [dashboard page](../../vast_herding_dashboard_20261120/npc_paired_trials.py) also runs standalone with Streamlit. To integrate it into the lab dashboard checkout, install its two CSV files, two Markdown files and Python page beside the main app and apply the adjacent navigation patch. The original Graph votes controls are independent.
