# Best methods so far · 12 December 2026

**The strongest result is a classifier for noisy labels.** Ordinary MaxHerding chooses the images. A local-covariance class prototype predicts their classes. It repeatedly beats strong published classifiers and acquisitions at 20–40% symmetric noise. The largest replicated advantage against the expanded comparison is on ImageNet50 BYOL. We still lack an acquisition rule that wins broadly with the original classifier.

| Method | Formula or single change | Reference | Most informative result |
|---|---|---|---|
| **MaxHerding + local prototypes** | Rescale each feature direction by its local variation, $v=\operatorname{unit}(S^{-1/4}(z-\bar z))$. Predict the nearest class mean in $v$. | Same MaxHerding labels, original MLP; also strongest available external methods and a matched global covariance prototype. | Symmetric 20–40% vs expanded references: CIFAR BYOL **34/42, +1.46**, SimCLR **36/42, +0.88**, ImageNet50 BYOL **38/42, +1.15**. On two new 20–50% draws over all three banks, **66/96, +0.67**. |
| **NPC + local prototypes** | Apply the same classifier to exactly the labels Netta's NPC keeps after AUM filtering. | Original NPC classifier; same labels with global covariance. | Two new 20–50% symmetric draws: **112/112, +7.42** vs NPC on CIFAR BYOL and **112/112, +4.51** on SimCLR. Local vs global contributed **+0.82** and **−0.18**, respectively. |
| **Two-mask NPC** | Score each target by $(O_j^{outer}+O_j^{inner})/2$, averaging the uncovered indicators from NPC's two AUM masks. | Original NPC with its original classifier; strongest of NPC, Weighted NPC and ProbCover with AUM. | CIFAR BYOL, symmetric 20–50%: **46/56, +0.82** vs NPC; **35/56, +0.21** vs the strongest of three. |
| **ProbCover with provisional neighborhood agreement** | First propose a batch with ordinary ProbCover. Weight each target by the fraction of its 14-image neighborhood assigned to the same provisional center. Run ProbCover again with these weights and label the final batch. | Original ProbCover, best of MaxHerding/U-Herding/ProbCover, and best of eight paper controls. Same native MLP. | Four budgets × four symmetric rates. Against the core three, CIFAR BYOL **12/16, +0.55**, SimCLR **12/16, +0.44**, ImageNet50 BYOL **0/16, −5.66**. Against all eight, **9/16, −0.44**, **4/16, −0.99**, and **0/16, −6.23**. |
| **Learned Gaussian and ball mixture** | Fit $a+bK+cO$ to class agreement of labeled pairs, $b,c\ge0$; choose the next 100 using $b$ times Gaussian gain plus $c$ times radius coverage gain. | MaxHerding, fixed 50/50 blend, and best of three original MLPs. | Fresh CIFAR SimCLR, symmetric 20–50%: **12/16, +1.04** vs MaxHerding (4 initial ties), **9/16, −0.34** vs the best of three. After the shared 100-label start: **9/12, +0.26** vs the best of three. |
| **Uncovered-neighbor MaxHerding** | $\omega_j=H_j$, the count of still-uncovered images in $j$'s radius ball. | MaxHerding; the best of MaxHerding, classifier U-Herding and ProbCover. | CIFAR BYOL, symmetric 20–50%: **42/56, +1.48** vs MaxHerding and **10/56, −1.38** vs the best of three. |
| **Relative-density MaxHerding** | $\omega_j=d_j/\operatorname{mean}_{t\in N_{13}(j)}d_t$. Here $d_j$ is the local reachability density used in the Local Outlier Factor. | MaxHerding and the strongest of the three core methods, same MLP. | Fresh CIFAR SimCLR, asymmetric 20–50%: **16/16, +0.77** vs MaxHerding, **0/16, −1.55** vs the strongest. On symmetric noise the latter score was **3/16, −1.36**. |
| **Graph-weighted ProbCover** | $\omega_j=\lVert A^{-1}\phi_j\rVert^2/(1+\phi_j^\top A^{-1}\phi_j)$, the reduction in graph-model variance from observing target $j$. | Plain ProbCover and both herding baselines, same original MLP. | CIFAR SimCLR, symmetric 20–50%: **14/16, +0.55** vs the best of three. On fresh annotations it scored **6/16, −0.17** against the same three. |

### Detailed comparisons

**Reading the tables.** Each entry gives strict wins / matched comparisons and mean test-accuracy gain in percentage points. The strongest reference is chosen separately at each budget. Fourteen budgets means 100 to 1,400 labels in steps of 100. Comparisons on one curve reuse images and overlap in their labeled sets.

### Classifiers on the same labeled images

Let $z$ be a unit image feature and $m_{13}(z)$ the mean of its 13 nearest other eligible training images. Set $S=\operatorname{Cov}(z-m_{13}(z))$ and $v(z)=\operatorname{unit}(S^{-1/4}(z-\bar z))$. For each observed class, average its labeled vectors and normalize to get $p_c$. Predict $\arg\max_c v(z)^\top p_c$. All geometry comes from the eligible training pool. The implementation floors eigenvalues at one millionth of their mean. The **global** control makes one change, $S=\operatorname{Cov}(z)$.

| Method | Change and reference | Where it worked | Where the claim weakens |
|---|---|---|---|
| **Local prototypes after MaxHerding** | Keep all MaxHerding labels and replace its MLP with the classifier above. Compare against the strongest available external method, including frozen graph diffusion. | At symmetric 20–40%, CIFAR-100 BYOL **34/42, +1.46**, CIFAR-100 SimCLR **36/42, +0.88**, ImageNet50 BYOL **38/42, +1.15**, STL-10 SimCLR **84/84, +1.71**. At 500–1,400 labels both CIFAR encoders won **30/30**. | At 100–400 labels the two CIFAR results were **4/12** and **6/12**. At 50% noise they were **7/14, −0.11** and **3/14, −0.63**. ImageNet50 still won **13/14, +1.67**, and STL-10 **27/28, +1.94**. |
| **Same local prototypes after NPC** | Keep Netta’s complete NPC acquisition and AUM filter. Replace only the final linear classifier, fitting prototypes on the same retained labels. | Two fresh symmetric 20–50% draws, fourteen budgets each. Against original NPC, CIFAR-100 BYOL **112/112, +7.42** and SimCLR **112/112, +4.51**. Against the matched global prototype the gains were **99/112, +0.82** and **35/112, −0.18**. | Against the expanded external references on the original 50% draw, BYOL **12/14, +2.91**, SimCLR **13/14, +1.90**, ImageNet50 **0/14, −45.45**. At 1,400 labels NPC retained 24 images representing 13 of 50 classes there. |
| **Global prototypes after MaxHerding** | Same images, labels and class means. Use the covariance of the original features. This is the simpler matched control. | On fresh CIFAR-100 SimCLR, **21/32, +0.51** vs the expanded external references. On that feature bank the local version scored **19/32, +0.24**. | Global scored **9/32, −1.33** on CIFAR-100 BYOL and **5/32, −3.07** on ImageNet50 BYOL. Choosing local or global separately for each encoder was examined after the results. |

**How much does the classifier change itself buy?** On the original 20–40% symmetric conditions, local prototypes beat the original MaxHerding MLP on exactly the same labeled images at **42/42 budgets on each bank**. The mean gains were **+9.43** on CIFAR-100 BYOL, **+6.62** on CIFAR-100 SimCLR and **+8.66** on ImageNet50 BYOL. Replacing global covariance with local covariance contributed **+1.43**, **−0.21** and **+3.27** on those same comparisons. The larger MLP differences include the benefit of switching to a prototype classifier.

**Fresh-draw check for MaxHerding with local prototypes.** Two new symmetric annotation draws, four rates (20%, 30%, 40%, 50%) and four budgets (200, 400, 800, 1,400) give 32 comparisons per bank. The published native panel includes MaxHerding, classifier U-Herding, released U-Herding, fixed and calibrated ProbCover, TypiClust and original NPC/Weighted NPC, plus same-label classifier controls. The expanded comparison also includes frozen graph diffusion and alternate classifiers on the labels retained by NPC.

| Dataset and features | Published native panel and same-label classifiers | Expanded external references | Expanded references plus matched global prototype |
|---|---:|---:|---:|
| CIFAR-100 BYOL | 32/32, +2.37 | 19/32, +0.47 | 19/32, +0.15 |
| CIFAR-100 SimCLR | 31/32, +1.33 | 19/32, +0.24 | 4/32, −0.74 |
| ImageNet50 BYOL | 31/32, +2.73 | **28/32, +1.29** | **28/32, +1.16** |
| All three | **94/96, +2.14** | **66/96, +0.67** | **51/96, +0.19** |

At 20–40% symmetric noise, the local classifier beat the expanded external panel on **all three feature banks at the same time** in 33/42 original rate–budget cells. At 500–1,400 labels this rose to **29/30**, with a mean gain of **+1.11** on the weakest bank at each cell. On two new draws the corresponding higher-budget result was **11/12, +0.80** at 800 and 1,400 labels. Across all four fresh budgets it was **13/24, +0.01**. The 500-label cutoff was examined after the original results. On fresh data, requiring both the local and global classifiers to win on all three banks at the two higher budgets gave **4/12**.

**Clean and human labels.** On the original clean data, MaxHerding with local prototypes beat the expanded references on CIFAR-100 BYOL **12/14, +1.13** and SimCLR **11/14, +0.47**. Clean ImageNet50 scored **5/14, −0.73**, and STL-10 **1/4, −1.83**. On official CIFAR-100N, the two CIFAR encoders scored **12/14, +0.995** and **11/14, +0.60**.

**Asymmetric 20–50% noise.** The same local prototype used the original MaxHerding image order on one archived annotation draw. The seven controls are the original MaxHerding, classifier U-Herding, fixed ProbCover, NPC, Weighted NPC, and SimpleShot and raw 1NN on MaxHerding's own labels. The wider comparison adds released U-Herding, calibrated ProbCover, TypiClust and 1NN on the labels retained by each NPC variant. All twelve controls now cover the same fourteen budgets on every bank.

| Dataset and features | Best of seven, all 14 budgets | Best of twelve, all 14 budgets | Global prototype alone, all 14 budgets |
|---|---:|---:|---:|
| CIFAR-100 BYOL | **47/56, +1.94** | 37/56, +0.91 | 54/56, +0.96 |
| CIFAR-100 SimCLR | **44/56, +1.73** | 33/56, +0.90 | 14/56, −0.32 |
| ImageNet50 BYOL | **56/56, +4.11** | **52/56, +3.63** | **56/56, +2.72** |

**The complete asymmetric comparison changes the conclusion.** All six classifier-control jobs and the final 80 released U-Herding fits finished. Each of the 14 budgets at all four rates now includes every external reference, including frozen graph diffusion, weighted kNN, prototype controls, the AUM-retained label readouts and all published acquisition MLPs. Local prototypes beat the strongest reference **29/56, −0.03** on CIFAR BYOL, **25/56, −0.64** on CIFAR SimCLR and **30/56, +0.29** on ImageNet50 BYOL. ImageNet50 won **23/28, +1.48** at 20–30% noise and **7/28, −0.91** at 40–50%.

On an independent CIFAR-100 SimCLR annotation draw over the same 45,000 eligible images, local prototypes won **12/16, +1.55** on asymmetric 20–50% vs the strongest of the three original MLPs. Adding graph diffusion, SimpleShot and 1NN on the identical MaxHerding labels gave **5/16, −0.78**. Requiring a win over the matched global prototype as well gave **0/16, −1.22**. The corresponding symmetric results were **14/16, +4.14**, **11/16, +0.39** and **2/16, −0.65**. All methods in this independent evaluation used the same reconstructed SimCLR features and clean test images.

A one-component test subtracted the total labeled feature sum divided by the number of classes $C$ from each class sum before normalizing the prototype. Under independently and uniformly flipped labels, the expected centered class sum is a positive multiple of its clean value for noise below $(C-1)/C$. On the fresh SimCLR draw the actual accuracy gain over local prototypes was **+0.038** on symmetric noise and **+0.008** on asymmetric noise. Neither gain justifies an additional component.

**Transfer to U-Herding.** At 20–40% symmetric noise, the lower accuracy of the MaxHerding and full-pool classifier U-Herding versions beat the expanded references in **34/42** on CIFAR BYOL, **35/42** on SimCLR and **35/42** on ImageNet50. On the two fresh draws these joint counts were **14/24, +0.51**, **16/24, +0.37** and **19/24, +0.86**. The two-selector subgroup was chosen after examining six selectors.

**Winning on all three feature banks at the same budget.** With the standard local classifier after MaxHerding, at 20–40% symmetric noise and 500–1,400 labels the local classifier beat the expanded external references on all three banks at **29/30** original budget–rate settings. On the two fresh draws the corresponding count was **11/12** at 800 and 1,400 labels. The average gain at the weakest bank was **+1.11** and **+0.80** points, respectively. Requiring both the local and global prototype to beat the external references on every bank yielded **16/30** and **4/12**. At clean labels, the fixed local classifier won on all three banks at **3/14** original budgets. The budget cutoff is a retrospective subgroup.

### Acquisition changes with the original evaluator

Across the original 20–50% symmetric-noise curves, plain ProbCover had the highest MLP accuracy among the three core references at **48/56** budgets on each CIFAR encoder. Classifier U-Herding reached the highest accuracy at **48/56** ImageNet50 budgets. These counts include ties.

| Method | Formula and direct reference | Strongest finding | Replication or stronger comparison |
|---|---|---|---|
| **Uncovered-neighbor MaxHerding** | Give target $j$ weight $H_j$, the number of its radius-0.65 neighbors that still have no labeled neighbor in that radius. Ordinary MaxHerding gives every target weight 1. Keep its Gaussian acquisition and original MLP. | CIFAR-100 BYOL against MaxHerding alone, clean **12/14, +0.84**, symmetric 20–50% **42/56, +1.48**, asymmetric 20–50% **50/56, +1.52**. CIFAR-100 SimCLR symmetric **49/56, +0.90**. | Against the pointwise best of MaxHerding, U-Herding and ProbCover on symmetric noise, BYOL **10/56, −1.38**, SimCLR **13/56, −0.59**, ImageNet50 BYOL **1/56, −2.85**. |
| **Two-mask NPC** | Original NPC scores each still-uncovered target using its outer AUM mask. Sum $(O_j^{outer}+O_j^{inner})/2$ over a candidate’s radius ball, using the two masks NPC already fits. $O=1$ means that target still lacks a center. Keep NPC’s original 500-epoch classifier. | CIFAR-100 BYOL, symmetric 20–50%, fourteen budgets per rate. **46/56, +0.82** vs original NPC and **38/56, +0.94** vs Weighted NPC. | **35/56, +0.21** vs the highest of NPC, Weighted NPC and ProbCover with the same AUM classifier. Clean **3/14, −0.89** vs those three. One annotation draw. |
| **Neighbor-smoothed targets** | Replace each coverage target $z_j$ by $t_j=\operatorname{unit}(z_j+m_{13}(z_j))$. Score raw candidates using the original Gaussian MaxHerding gain or original ProbCover balls around the smoothed targets. Training and evaluation use raw features. | Gaussian version, clean ImageNet50 BYOL, cosine 1NN. **13/14, +0.42** vs eight control trajectories, **12/14, +0.31** on separate held-out images. Ball version, original MLP, symmetric 20–50%. **16/16, +3.47** vs calibrated ProbCover on CIFAR-100 BYOL and **16/16, +3.29** on SimCLR. | Gaussian version lost on clean CIFAR BYOL **0/14, −5.29** vs six controls. The ball versions won **0/16** and **4/16** vs the best of MaxHerding, full-pool U-Herding and fixed/calibrated ProbCover. The ImageNet50 official-test interval for +0.42 was **[−0.10, +0.91]**. |
| **Center-weighted CovHerding** | $\omega_j=H_j(1+u_j)$. $H_j$ counts still-uncovered neighbors inside radius 0.65. $u_j$ is the chance that resampling labeled backup neighbors changes its nearest-label prediction. Use weighted ProbCover or Gaussian MaxHerding, as specified. | Radius version, CIFAR-100 SimCLR, original MLP, 20% symmetric noise **12/14, +0.72** vs the best of MaxHerding, U-Herding and plain ProbCover. Gaussian version on Barlow Twins at 40% and 50% scored **12/14, +2.09** and **12/14, +1.26**. | On a fresh 40k SimCLR pool/noise draw the linear radius version scored **3/4, +0.04** at 20% against four controls including calibrated ProbCover. The Barlow 40–50% result failed on the first fresh draw. |

### Graph-weighted ProbCover in the original classifier

Ordinary ProbCover gives one vote to each newly covered image. Replace that vote with $\omega_j=\lVert A^{-1}\phi_j\rVert^2/(1+\phi_j^\top A^{-1}\phi_j)$, where $\phi_j$ describes image $j$ on the unlabeled graph and $A=I+\sum_{i\in L}\phi_i\phi_i^\top$. A direction gets more weight when the current labeled images tell us less about it. The radius and the 300-epoch evaluation MLP are identical within each comparison. The four checkpoints are 100, 400, 800 and 1,400 labels.

| Dataset and features | Labels | Compared with | Wins and mean gain |
|---|---|---|---:|
| CIFAR-100 SimCLR, original draw | Symmetric 20–50% | Plain fixed-radius ProbCover | **15/16, +0.69** |
| Same original experiment | Symmetric 20–50% | Strongest of MaxHerding, full-pool U-Herding and fixed ProbCover | **14/16, +0.55** |
| Same original experiment | Symmetric 20–50% | Above three plus released U-Herding, calibrated ProbCover and TypiClust | **13/16, +0.39** |
| CIFAR-100 SimCLR, fresh annotations, same 45k eligible images | Symmetric 20–50% | Plain fixed-radius ProbCover on the fresh labels | **6/16, −0.14** |
| Same fresh experiment | Symmetric 20–50% | Strongest of MaxHerding, full-pool U-Herding and fixed ProbCover | **6/16, −0.17** |
| CIFAR-100 BYOL, original | Symmetric 20–50% | Strongest of the three core references | **9/16, +0.12** |
| ImageNet50 BYOL, original | Symmetric 20–50% | Strongest of the three core references | **0/16, −8.14** |

The SimCLR clean result was **1/4, −0.55** against the three core references. The fresh SimCLR evaluation used the same training rows, official test set, and independently reconstructed features, with a shared CPU implementation of the original MLP for all arms. At 800 labels the new rule beat its ProbCover parent on every fresh noise rate. At the other three budgets combined it won **2/12**.

With raw cosine 1NN at all 14 budgets, graph-weighted ProbCover beat the strongest core reference on symmetric 20–50% in **4/56, −1.05** on CIFAR BYOL, **18/56, −0.15** on CIFAR SimCLR and **1/56, −5.24** on ImageNet50. The graph-weighted Gaussian MaxHerding arm scored **0/56, −5.66**, **3/56, −0.82** and **3/56, −2.12**.

**Class-discovery weighting.** On fresh full-pool CIFAR-100 SimCLR we tested $\omega_j=1+s_j/13$, where $s_j$ counts how many of the 13 nearest labeled images have an observed class seen only once in the entire labeled set. Use unit weights after all classes appear. Across 20–50% symmetric noise it won **5/16, +0.05** vs its MaxHerding parent and **2/16, −1.33** vs the three core references. At 400 labels it found the same number of true classes as ordinary MaxHerding in five of six conditions and one fewer in the sixth. On clean ImageNet50 the original first 100 already represented all 50 classes, giving identical selections throughout.

**Relative density.** Downweighting locally isolated targets improved Gaussian MaxHerding on fresh CIFAR-100 SimCLR at every asymmetric checkpoint. Plain ProbCover was stronger. Using the same relative-density weight inside ProbCover lost all **16/16** asymmetric comparisons against its own parent (mean **−1.11**). On STL-10 SimCLR at symmetric 20–50%, weighted MaxHerding scored **3/32, −3.26** and weighted ProbCover **0/32, −4.59** against the three core methods. All 152 native classifier and 532 raw 1NN checkpoints finished.

1. For each unlabeled training image $j$, find its 13 nearest other training images $N_j$ in unit-feature Euclidean distance. Let $r_t$ be the distance from $t$ to its thirteenth neighbor.
2. Compute $d_j=1/\operatorname{mean}_{t\in N_j}\max(\lVert z_j-z_t\rVert,r_t)$ and $\omega_j=d_j/\operatorname{mean}_{t\in N_j}d_t$. A target with density 2 among neighbors averaging 4 contributes half a vote. The original methods give every target one vote.
3. Start with zero labels. MaxHerding chooses the candidate $i$ maximizing $\sum_j\omega_j[K_{ij}-a_j]_+$, where $a_j$ is the best Gaussian similarity to a previously selected image. ProbCover sums the same weights over newly covered targets in the candidate's radius-0.65 ball. Update coverage after each choice, obtain labels in batches of 100 and train the same original MLP in both arms.

Two additional target weights were evaluated on independent 5,000-image CIFAR-100 and STL-10 SimCLR pools. At symmetric 20–50%, with two annotation draws and the original MLP at four budgets:

| Target weight in Gaussian MaxHerding | CIFAR vs strongest Max/U/ProbCover | STL vs strongest Max/U/ProbCover |
|---|---:|---:|
| Normalize each graph coordinate to unit length before computing its variance reduction | 13/32, −0.31 | 0/32, −3.64 |
| Local label uncertainty divided by local evidence, $(1-\sum_c p_c^2)/(n+2)$, with $n$ labeled neighbors | 6/32, −1.16 | 2/32, −2.08 |

**Prototype-deletion weighting.** Fit one class prototype from the labeled examples of each observed class. For every target $j$, count the labeled examples whose removal would change its prototype prediction: $\omega_j=\sum_{i\in L}\mathbf1[f_{L\setminus\{i\}}(j)\ne f_L(j)]$. Replace the unit weight in raw MaxHerding with that count. On full-pool CIFAR-100 SimCLR, it won **0/40** original-MLP comparisons against the strongest MaxHerding, U-Herding and ProbCover reference. The means were **−3.55** on clean data, **−3.66** on symmetric noise, **−3.23** on asymmetric noise and **−3.69** on official CIFAR-100N. Zero weights left 58% of clean targets without a vote after 1,300 labels.

### Supporting results

- [MaxHerding prototype formulas and original/fresh comparisons](prototype_maxherding_20261211/CONCLUSIONS.md) · [Per-budget expanded comparisons](prototype_diffusion_control_20261211/paired.csv) · [Matched global and published controls](prototype_maxherding_20261211/confirmation/paired.csv) · [STL-10](prototype_stl10_20261211/RESULTS.md)
- [Fresh ordinary and Weighted NPC runs](prototype_fresh_draws_20261211/RESULTS.md) · [NPC against expanded references](prototype_transfer_20261211/expanded/RESULTS.md) · [Original 100–400-label NPC prototype experiment](../local_evidence/RESULTS.md)
- [Two-mask NPC](npc_two_masks_20261211/RESULTS.md) · [Smoothing and the equal-degree control](consensus_probcover_20261211/RESULTS.md) · [ImageNet50 clean 1NN and intervals](consensus_target_20261211/imagenet50/paper_all_summary.csv)
- [Original CovHerding and replications](balanced_coverage_20261211/family_results.md) · [Linear and nonlinear SimCLR confirmation](simclr_curvature_confirmation_20261211/gate.csv) · [Graph-variance budget-level pairs](graph_variance_weight_20261211/paired.csv)
- [Uncovered-neighbor versus stronger controls](graph_variance_weight_20261211/archive_fixed_methods.csv) · [All acquisition curves by bank](adaptive_coverage/split_20261208/exports) · [Independent full-pool SimCLR classifier scores](graph_variance_weight_20261211/portable_full/native.csv)
- [Asymmetric prototype results and control definitions](prototype_asymmetric_20261211/RESULTS.md) · [Every paired asymmetric budget](prototype_asymmetric_20261211/paired.csv) · [Class-discovery experiment](discovery_mass_20261211/paired.csv)
- [Relative-density target weights](relative_density_weight_20261212/RESULTS.md) · [Fresh SimCLR prototypes](prototype_asymmetric_20261211/fresh_simclr/RESULTS.md) · [Centered class sums](prototype_asymmetric_20261211/fresh_simclr/centered_labels/RESULTS.md)
- [Simultaneous wins on all feature banks](prototype_family_20261212/summary.csv)
- [Deletion weights and the matched prototype-margin control](prototype_jackknife_20261212/RESULTS.md)
- [Provisional neighborhood agreement](provisional_agreement_20261212/PROTOCOL.md) · [Every paired comparison](provisional_agreement_20261212/paired.csv) · [Independent-draw confirmation design](provisional_agreement_20261212/CONFIRMATION.md)
- [Learned Gaussian and ball mixture](learned_ball_gaussian_20261212/RESULTS.md) · [Graph-angle and raw-angle weights](semantic_task_error_20261212/RESULTS.md) · [Posterior-predictive prototypes](predictive_prototypes_20261212/RESULTS.md) · [Prototype priors and published Correct & Smooth](prototype_prior_diffusion_20261212/RESULTS.md)
