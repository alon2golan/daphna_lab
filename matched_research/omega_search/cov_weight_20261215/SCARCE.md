# Dividing uncertainty between competing centers

The training-only profile of previously selected images suggests the graph can suppress isolated uncertain examples. On clean ImageNet50 at budgets 500 through 1,400, images selected by the published U-Herding implementation had mean cosine similarity 0.620 to their nearest earlier labeled example. Consensus margin selections had 0.680. The same calibrated classifier on earlier consensus labels gives those two groups mean uncertainty 0.453 and 0.294 respectively after excluding images it has already seen. This is descriptive. The selectors have different earlier images and the profile does not prove a causal explanation.

Change only the acquisition weight from the existing Calibrated margin rule. Keep its shared-vote kernel K from the three fixed ProbCover balls, graph directions z, full candidate pool, teacher training, all labels, classifier evaluation, 100 at a time, first 100, and immediate updates to coverage and support. Use the same normalized training features in each arm and canonical clean and fixed human labels, verified in full before subsetting each CIFAR bank. ImageNet50 uses clean annotations. No ground truth outside those observed, validation or test data enter acquisition.

Let u_j = 1 minus the difference between the highest two calibrated probabilities for target j. Write m_j = sum over selected s of (z_s dot z_j)². Before choosing the next batch, compute D_j = sum_i K_ij over all eligible training images, once. Normalize D by its minimum for numerical precision. Scaling the entire vector by a constant has no effect on exact greedy selection.

    omega_j = u_j / ((1+m_j) D_j^a)

* Calibrated margin, a=0. Reuse the immutable data from CONSENSUS.md. Replay its trajectories as a check.
* Equal share, a=1. Before existing coverage is subtracted, the total initial credit given to target j by all centers is proportional to u_j/(1+m_j), regardless of its number of neighbors.
* Confidence share, primary, a=1−mean_j u_j. This is the geometric interpolation of the first two weights. Stay close to coverage when the network has no clear winner across the pool. Share credit more when it has learned the classes. Use one exponent per batch and no per-encoder tuning.

As for Calibrated margin, only the multiplier is one for the entire first batch. Use the same immediate support discount from the first selection. Freeze 10 orders through 2,000 before scoring predictions. Check that the two new arms preserve every calibration prefix, and report clean 1NN and 300-epoch CPU MLP for each at 100 through 1,400 labels against the strongest reference per budget, including the published U-Herding control. Evaluate clean and CIFAR-100N separately. Keep all 1NN checkpoints to 2,000. Require a clear positive effect on the matched control before scaling this to more settings. This pilot uses previously explored test and validation sets.

## Results

[Open the ablation](http://127.0.0.1:18510/coverherding-ablation) and select **Uncertainty weights**, then **Accuracy vs. reference**. Calibrated margin isolates the one change. Best of three takes the highest accuracy at that budget among MaxHerding, full-pool and published U-Herding and the fixed ProbCover experiments. The strongest reference can vary by classifier. Count strict wins, including ties in the denominator. Report the mean paired difference in percentage points across the same 14 budgets at each bank. Repeated budgets share training and test images. These counts are descriptive and are not independent replications.

| Clean, 100–1,400 | 1NN vs parent | 1NN vs strongest | MLP vs parent | MLP vs strongest | Beats strongest with both |
|---|---|---|---|---|---|
| Confidence share | 11/42 −0.41 | 19/42 −0.19 | 22/42 +0.13 | 23/42 +0.33 | 17/42 |
| Equal share | 6/42 −0.89 | 13/42 −0.66 | 12/42 −0.18 | 20/42 +0.03 | 11/42 |
| [Class pair](CLASS_PAIR.md) | 7/42 −0.96 | 15/42 −0.74 | 12/42 −0.27 | 18/42 −0.06 | 14/42 |
| Winner only | 7/42 −0.83 | 15/42 −0.60 | 18/42 −0.08 | 18/42 +0.13 | 12/42 |

Confidence share won 12/14 MLP comparisons against the strongest reference on SimCLR (+0.92), but only 7/14 against its parent (+0.02). On ImageNet50 its +0.45 over the parent shrank to +0.06 against the strongest reference. At 1,400 on clean BYOL, SimCLR and ImageNet50, the rule changed 405, 286 and 530 images respectively. The selection changed substantially even when accuracy barely moved.

| CIFAR-100N, 100–1,400 | 1NN vs parent | 1NN vs strongest | MLP vs parent | MLP vs strongest | Beats strongest with both |
|---|---|---|---|---|---|
| Confidence share | 6/28 −0.32 | 15/28 +0.16 | 23/28 +0.55 | 20/28 +0.34 | 12/28 |
| Equal share | 5/28 −1.02 | 7/28 −0.54 | 19/28 +0.53 | 17/28 +0.32 | 7/28 |
| Class pair | 5/28 −0.50 | 10/28 −0.02 | 22/28 +0.92 | 22/28 +0.71 | 10/28 |
| Winner only | 8/28 −0.15 | 18/28 +0.33 | 22/28 +1.05 | 17/28 +0.84 | 12/28 |

[Symmetric-noise follow-up](SCARCE_NOISE.md) checks only the two endpoints of the requested range. The stronger human-label MLP evidence warranted a separate check. All human-label scores use the same official fine-label vector, verified against all 50,000 training labels before applying eligible indices, and clean test targets. The SHA-256 is fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319.

## Reproduce

Use the feature banks and pinned local trainer in [Calibrated margin](CONSENSUS.md), with one BLAS thread per process. Run from this directory. The training-only profile uses the cached consensus fits made by that study. The locked CSVs and order arrays suffice for the scorecards. The script checks every order against its recorded ordered label digest before evaluating either classifier.

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
    python selection_profile.py
    for b in byol simclr imagenet50
    do
        for c in clean cifar100n
        do
            if [ "$b" = imagenet50 ] && [ "$c" = cifar100n ]; then continue; fi
            python scarce.py "$b" "$c"
            python class_pair.py "$b" "$c"
        done
    done
    python scarce.py lock
    python class_pair.py lock
    python scarce_score.py score
    python scarce_score.py class_pair score
    for b in byol simclr imagenet50
    do
        for m in confidence equal
        do
            python scarce_score.py "$b" "$m" 0 1
        done
        for m in pair winner
        do
            python scarce_score.py class_pair "$b" "$m" 0 1
        done
    done
    python scarce_score.py mlp
    python scarce_score.py class_pair mlp

The two lock hashes are d83413489357ff05e385f2b7b266d3cf9215983efd0d53f689c9d5d8f4165c17 and 16528af9d55f8a8002e561ca7f3aef6d262ac4d05fff23be4ae3f052953d958d.
