# Does the visual part repeat the graph signal?

## Plan fixed before selection

The [Fixed mix](VIEW_AVERAGE.md) uses the average of a graph similarity and a visual similarity to measure how much support a target has. Does the second similarity add detail, or does it help by confirming the same structure twice? Change only the vector in this second comparison. The acquisition kernel, pool, 100-label batches, evaluation features and classifiers are identical.

Let F contain the original centered unit features, one row per training image. Let Z contain the original unit graph directions, also by rows. Give Z a thin orthonormal basis Q. Decompose F exactly into P=Q(QᵀF) and R=F−P. P is the least-squares prediction of the visual features using the graph, and ZᵀR=0. For a graph with perfect one-hot class directions, P gives each image the mean visual vector of its class and R is what makes it different from that mean. No true class or estimated label is needed.

Keep the usual three-ball shared kernel and MaxHerding marginal. Set omega_j = 1/(1 + sum over selected s of ((z_j dot z_s)^2 + (v_j dot v_s)^2)/2). Recompute immediately after each selection. Use v=F for the fixed control, unit rows of R for **Residual detail** (primary) or unit rows of P for **Graph prediction**. Verify every control decision. Do not change how test predictions are computed.

Use the same five banks, strict validation order, 300-epoch MLP advancement criterion and endpoint definitions as in VIEW_AVERAGE.md. Compare against the parent and strongest references separately. Primary comparison is clean 1NN, 100–1,400 labels in steps of 100. Include all synthetic conditions and aligned human annotations as distinct secondary endpoints. Validate the 50,000 clean classes against each CIFAR bank before selecting any subset. The official fixed human vector is shared by all arms, and evaluation always uses original clean test labels. This experiment is exploratory because of previous uses of the same tests.

## Additional checks specified after seeing 41/42

Graph prediction reached the preselected advancement rule versus the three paper families, winning 41/42. It gained only +0.030 points vs the parent. After seeing these exploratory results, repeat a sensitivity check on the same five previously defined 80% subsets per primary bank. Rebuild the graph and visual predictions from each subset, reproduce the fixed mix in each, and compare against that parent and the best available ball selectors. Include all noise conditions and separate human labels. Require positive means in at least 12/15 pools against the fixed parent before favoring the extra step. The old pools have no MaxHerding or U-Herding orders. A separate test-image bootstrap will check all nine visual comparisons together and compare the new variants directly to the parent. These checks share data with the original experiments.

## Evidence

Open [Feature split in coverherding ablation](http://127.0.0.1:18510/coverherding-ablation?study=graph-prediction). The reference defaults to the strongest of MaxHerding, U-Herding (published and full pool) and the fixed ProbCover controls at each budget. Choose **Fixed 50/50 mix** to isolate the projection. Under **Scorecard** see the wider comparison and confidence intervals. Under **80% subsets** choose Graph prediction on the plots or use its scorecard rows.

All 10,000 control decisions matched. The [frozen manifest](view_split_lock.csv) has digest 56eaede1100d745dd8d8bf30da7c44e184990fcd43d4e7b4ea7c1fc0cf607676. On the training validation split Graph prediction beat Residual detail in each primary bank. Its validation gain over the fixed mix averaged +0.047 on BYOL, zero on SimCLR and +0.072 on ImageNet50. The chosen weight changed 82, 135 and 89 images respectively at 1,400 labels. The same original features were used to evaluate every arm.

| Clean bank | 1NN vs strongest of three | 1NN vs fixed mix | MLP vs strongest of three | MLP vs fixed mix |
|---|---:|---:|---:|---:|
| CIFAR-100 BYOL | 14/14 +0.578 | 10/14 +0.033 | 9/14 +0.111 | 7/14 −0.069 |
| CIFAR-100 SimCLR | 14/14 +0.703 | 3/14 −0.141 | 13/14 +0.704 | 6/14 +0.061 |
| ImageNet50 BYOL | 13/14 +0.991 | 11/14 +0.197 | 0/14 −1.386 | 7/14 −0.011 |
| Primary three | 41/42 +0.757 | 24/42 +0.030 | 22/42 −0.190 | 20/42 −0.006 |

Numbers are strict budget wins and mean accuracy differences in percentage points. The [only loss](view_split_paired.csv) for 1NN is ImageNet50 at 100 labels, 69.36% vs 71.52%. Through 2,000 the record is 58/60. The two secondary CIFAR banks each give 10/14 through 1,400, +0.542 on Barlow Twins and +0.382 on MoCo, without a published U-Herding run on these banks. The 1NN results are specific to the clean setting.

| Selection rule vs strongest three, cosine 1NN | Clean | Symmetric 20–50% | Asymmetric 20–50% | Human CIFAR-100N |
|---|---:|---:|---:|---:|
| Fixed mix | 37/42 +0.728 | 69/168 −0.205 | 90/168 +0.020 | 16/28 +0.231 |
| Residual detail | 37/42 +0.606 | 75/168 −0.204 | 78/168 −0.220 | 13/28 +0.199 |
| Graph prediction | 41/42 +0.757 | 73/168 −0.236 | 83/168 −0.122 | 20/28 +0.262 |

These secondary noise results use one paired draw for each synthetic condition. The human labels are the fixed verified vector with digest fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319. Graph prediction wins 7/28 (−0.638) on human labels under the CPU MLP.

## What survives stronger checks?

* Against [individual references](view_split_controls.csv), Graph prediction wins 42/42 clean 1NN comparisons vs MaxHerding (+3.31), 42/42 vs published U-Herding (+4.50), 42/42 vs full-pool U-Herding (+4.01), 41/42 vs fine ProbCover (+0.90), and 41/42 vs NPC (+3.90). NPC uses AUM-retained labels. Scores against separate controls do not add together.
* The 41/42 record becomes 40/42 (+0.690) when NPC joins the best-of-three comparison. Allowing the three families the strongest of seven ProbCover radii at each budget gives 38/42 (+0.615). The broader measured group gives 33/42 (+0.398). It adds NPC, calibrated ProbCover, TypiClust and the six [Fermat ProbCover](https://arxiv.org/abs/2611.13448) controls to the main comparison. In that broader group the BYOL mean shrinks to +0.073. The seven-radius check and the broader group are separate.
* The [simultaneous 95% intervals](view_split_family.csv) against the three families are +0.12 to +1.03 BYOL, +0.10 to +1.30 SimCLR, and +0.07 to +1.92 ImageNet50. Each of 2,000 class-stratified resamples keeps all budgets of a test image together, shares CIFAR resamples across feature banks, and reselects the best reference in each budget. The adjustment covers nine two-view variants across three primary banks. It omits previous searches, radius tuning and training-pool variation. The [paired intervals against the parent](view_split_intervals.csv) show limited evidence of improvement. On SimCLR the difference is negative.
* On [15 overlapping subsets](view_split_pool_summary.csv), the average gain is positive in all 15 against the best available ball coverage, 180/210 budget wins (+0.737). Against the fixed mix only 7/15 subsets improve, 101/210 wins (−0.017). The parent reproduced all 21,000 decisions, with lock digest b9d549c2147db18be3be44f6f2ca6bb81aee6d74139e8c682cd7d2e4e00ee929. These subsets do not include U-Herding or MaxHerding and share the original test set.

**Conclusion.** There is a strong clean 1NN result for the two-view family. The projection has the highest primary win count. There is little reason to prefer its extra step over the fixed mix on a new pool. The MLP reversal on ImageNet50, prior test exposure and broader controls limit any claim of general superiority.

## Relation to existing work

The weighted greedy sum builds on [MaxHerding](https://arxiv.org/abs/2407.12212), [U-Herding](https://arxiv.org/abs/2412.20644) and [ProbCover](https://arxiv.org/abs/2205.11320). [Rustamov et al.](https://arxiv.org/abs/2606.22002) use a graph diffusion kernel and greedy facility location in medical imaging. Graph selection and the least-squares projection are established components. The specific hypothesis here is to count graph-predicted visual overlap in the changing target weight. Neither priority nor state of the art is established. No direct comparison to the medical imaging study was run.

For a compact implementation let B be the least-squares map from Z to F. The prediction is ZB. Since (z_i B)(z_j B)ᵀ = z_i (BBᵀ) z_jᵀ, the second cosine is also a normalized inner product on the original graph coordinates using a C by C positive semidefinite matrix. The actual experiment uses thin QR and blocks of 128 feature columns. It never forms an N by N projection matrix.

## Reproduction

Use the same single-thread environment as [the two-view benchmark](VIEW_AVERAGE.md).

    for b in byol simclr imagenet50 barlow moco; do python view_split.py "$b"; done
    python view_split.py valid
    python view_split.py test
    for b in byol simclr imagenet50; do
        for i in 0 1; do python view_split.py fit "$b" "$i" 2; done
    done
    python view_split.py mlp
    python view_split_report.py
    python view_split_check.py
    for b in byol simclr imagenet50; do python view_split_pools.py "$b"; done
    python view_split_pools.py score
    python test_two_chances.py
    python ../../../vast_herding_dashboard_20261120/test_chance_weight_panel.py
