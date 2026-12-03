# Continuing the released U-Herding asymmetric-rate replication

The original screening gate passed all four asymmetric rates against both the actual released margin and the matched effective unit. The six new rate/folds are already submitted. The final dataset contains 90 new native scores and 90 existing five-budget scores (clean, fixed official CIFAR-100N and the separate asymmetric-40 draws). The same row counts apply to cosine 1NN. Each new fit uses all ordinary purchased labels and its assigned evaluation seed. The two folds share a feature bank and test set.

**Cluster**. The project is `/cs/labs/daphna/tomn/projects/cifar100_released_weight_asym_rates_20261203`. Preparation 32758676 succeeded. Acquisition 32758677 contains 18 tasks with a maximum of two concurrent A5000s. Native evaluation 32758678 depends on each matching acquisition. Strict export 32758703 waits for all 18 native trajectories. At 22:44 Israel time on 3 December the first H trajectory reached 2,000 verified purchases, the first margin and unit orders had reached 1,700 each and four native H checkpoints existed. No complete new three-arm native comparison was available then.

**Partial update.** Run in the local repository root. These commands read existing data; they submit no training. The collector publishes an arm once all five of its budgets have been fitted. If there is no full new arm, keep the previously available rows. Each completed rate/fold needs all three arms for a paired summary.

```bash
local_rates=matched_research/omega_search/adaptive_coverage/published_uherding/weight_only/asymmetric_rates
host=tomn@phoenix-gw.cs.huji.ac.il
sock=/tmp/daphna-lab-ssh-502/gateway.sock
projects=/cs/labs/daphna/tomn/projects
cluster_rates="$projects/cifar100_released_weight_asym_rates_20261203"
ssh -S "$sock" -o BatchMode=yes "$host" "cd '$cluster_rates' && bash job.sh collect --partial"
rsync -a -e "ssh -S $sock -o BatchMode=yes" \
  --include=new_accuracy.csv --include=new_one_nn.csv --exclude='*' \
  "$host:$cluster_rates/" "$local_rates/"
/Users/tomno/miniconda3/bin/python "$local_rates/score.py" --partial
```

**Final.** When 32758703 completes, copy the two new CSVs using the same rsync command. The original published-margin confirmation files already reside in `published_uherding/confirmation/`. The previous H/unit confirmation has its own native exporter. After that exporter finishes, ensure both of its verified CSVs are available locally. Then run the strict join.

```bash
rsync -a -e "ssh -S $sock -o BatchMode=yes" \
  --include=accuracy.csv --include=one_nn.csv --exclude='*' \
  "$host:$projects/cifar100_released_weights_fresh_20261203/" "$local_rates/../confirmation/"
/Users/tomno/miniconda3/bin/python "$local_rates/score.py"
```

A complete export has 180 rows each in `accuracy.csv` and `one_nn.csv`, 360 in `paired_cells.csv`, 72 in `paired_summary.csv` and 12 in `decisions.csv`. In Streamlit open the released U-Herding study and its asymmetric-family replication. Read `decisions.csv` with `metric=mlp`. A rate passes if both folds separately reach +0.50 pp and 4/5 strict wins over each of margin and unit. [Protocol](PROTOCOL.md) · [Original launch gate](original_gate.csv)

**If a job fails.** Check `order-32758677_<index>.log`, `head-32758678_<index>.log` and `export-32758703.log` in the cluster directory. `design.py` defines the array index order. The acquisition code resumes from verified purchase histories and native training reads verified completed checkpoints. Use the same root, assigned annotations, seed-zero acquisition and A5000 for any acquisition retry. Compare new and existing fits only through the strict score join. Unmet criteria, incomplete folds and cosine-only gains remain distinct in the final interpretation.
