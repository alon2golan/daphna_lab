# ImageNet50 overnight filter study, 15 December 2026

## Submitted work

| Stage | Array | Scope |
|---|---|---|
| Acquisition and original 500-epoch linear classifier | 32970564 | 25 histories, six concurrent at most |
| Local, Global and 1NN | 32970569 | One job after each history. Compare the retained subset and all labels from that history. |
| Standard 300-epoch MLP | 32970570 | One job after each history. Use its retained subset. |

Phoenix work directory is /cs/labs/daphna/tomn/projects/imagenet50_npc_ablation_20261215. Each downstream array uses aftercorr. These are new histories. Existing acquisition, classifier and VAST arrays continue separately. At submission the shared CPU quota was occupied. Submission does not establish completion. Query the scheduler by job ID and check outputs before reporting.

## Controls

Preserve ImageNet50 BYOL, 57,847 eligible images, the shared observed-label vector for each condition, clean validation and 2,500 clean test images, seed 0 and the official source hash. The source CLI uses 100 labels per outer round with the released internal 50-image subdivisions. The original linear evaluator uses all 500 epochs, including between saved checkpoints. Save 100–2,000 every 100, then 2,500–10,000 every 500. Cover clean and symmetric 20, 30, 40 and 50 percent in separate runs. No human correction or clean supervision for acquisition.

| Arm | Paired reference | Single difference |
|---|---|---|
| cv65 | Archived AUM at 0.65 | Replace LowBudgetAUM with released CrossValidation inside acquisition and at the final fit. |
| drop65 | Archived AUM at 0.65 | Enable released selection-only noise dropout. |
| median65 | Archived AUM at 0.65 | Change the fake-class percentile from 80 to 50 during both filter calls. |
| aum85 | Archived AUM at 0.65 | Change only the radius to 0.85. |
| cv85 | aum85 or cv65 | Change only the filter versus aum85, or only the radius versus cv65. |

The radius of 0.85 is exploratory and comes from the prior plain ProbCover test sweep. This is a BYOL comparison. The paper uses DINOv2 on ImageNet50. All settings are frozen before reading results. Use matching checkpoints only. If no label survives a filter, status.json records the earliest such budget. Never fill later budgets with zeros. Cache temporary checkpoints on the compute node and preserve final outputs under runs, panels and mlp.

## Tomorrow

Check the five control histories from imagenet50_covsplit_20261208/npc_reference and the 10k extension in neighbour_10000_20261215. Check each runs/arm/case/status.json against the 36 planned budgets. Verify each saved membership and annotation hash before pairing scores. Report results by noise rate, evaluation classifier, and budget range. Use a common observed budget interval for averages and disclose incomplete trajectories. Put filter variants in Neighbour ablations. Preserve the original main panel.

The two independent repeats of the Local and Global classifier study use ablations/class_metric/confirm.py and the 54 configurations in schema.py. Each draw uses the same known labels as the previous long-grid draw, a new block of ten random orders, MaxHerding and ProbCover, all three banks, the separate official human vector, four noise rates and clean labels. Check logs/confirm.log and confirmation/{1,2}. Each draw should have 216 atomic count files. The identical clean and human cells on deterministic selectors are checked against draw 0 and reused.

For protected VAST check itai_classifier_20261215, export with classifier_sync.py and inspect matches in the main classifier tab. The 4,227 planned cells are separate from the counts above.
