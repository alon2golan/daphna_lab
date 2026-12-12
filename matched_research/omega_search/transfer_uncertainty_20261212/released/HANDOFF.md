# Collect the released-selector experiment

The Phoenix directory is `/cs/labs/daphna/tomn/projects/transfer_uncertainty_20261212/released`. [Job receipts](jobs.csv) include both the original failed geometry chain and the repaired `retry1` chain. The design is 29 conditions, four independent trajectories, four native budgets and fourteen raw 1NN budgets. Expected totals are 464 native and 1,624 1NN checkpoints.

From the repository root, with an authenticated Phoenix socket, run

```sh
bash matched_research/omega_search/transfer_uncertainty_20261212/released/sync.sh
python3 matched_research/omega_search/transfer_uncertainty_20261212/released/report.py
```

### What the recovery verified

- The remote `weights.py` and `PROTOCOL.md` digests now equal the shared protocol in [deployment.json](deployment.json). The earlier deployment used the published margin when all weights vanished. The correction uses unit weights on unlabeled targets. The report checks every recorded round and quarantines any trajectory invoking the old convention. See [fallback counts and model checks](order_checks.csv).
- BYOL uses A5000 GPUs, SimCLR and ImageNet50 use A10 GPUs. Every bank passed both its 100-label and 200-label archived order checks. Every measured arm must use the same hardware as its matched parent. The authors’ selector commit is `75299cd2acaba2a47d5f5218f2b55c28f308aaf7`.
- An unmodified released-margin trajectory is rerun on each bank, using each arm’s own previous labels. The report verifies the live parent's effective weights against every stored native-margin hash. The independent historical release remains part of the published panel. Every claimed identical history must match both the order-and-label digest and the classifier accuracy. [Rerun audit](parent_replay.csv).
- At 50% symmetric noise on ImageNet50 the unmodified rerun and archive selected the same 100 images in the 701–800 batch in a different order. At 801–900, overlap dropped to 63. This affects the comparison. At 1,400 labels the live parent scored 74.88% and the independent archive 76.52%. Keep their scores separate.

### Interpretation

On symmetric noise the proposed transfer rule failed the prespecified extension criterion across the three original banks. On ImageNet50, simple point confidence beat the rerun margin at 10/16 checkpoints (+0.78 pp) and the best of eight at 8/16 (+0.25 pp). Its best-eight gains at 400 labels were +1.08, +3.28, +1.08 and +1.56 pp for 20%, 30%, 40% and 50% noise respectively. That budget-specific observation was made after inspection. Point confidence won 0/16 against the eight on each CIFAR bank. [Results and all paired comparisons](RESULTS.md).

### Additional ImageNet50 budgets

Phoenix array 32915447 evaluates the existing margin and point-confidence ImageNet50 histories at the ten additional 100-label steps per symmetric rate. Its outputs are isolated from the four original budget scores. Run `bash matched_research/omega_search/transfer_uncertainty_20261212/released/imagenet50_confirmation/sync.sh` to check the original screen scores, order hashes, observed label hashes and native classifier receipts before updating the [separate report](imagenet50_confirmation/RESULTS.md).
