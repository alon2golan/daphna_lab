# ImageNet50 NPC filter diagnosis

The [NPC paper, §4](https://arxiv.org/pdf/2504.04506#page=6) and Netta Shafir's 2025 thesis, §4.1–4.2, distinguish two experiments. The ImageNet50 symmetric-noise experiment used DINOv2 representations and tested 20%, 50% and 80%. The ResNet-18 experiment used LowBudgetAUM. The linear evaluation used CrossValidation. The paper averages five runs and reports improvement over random acquisition against expected clean samples per class. Its methods section and Appendix F describe overestimation of noise by LowBudgetAUM and a noise-dropout intervention during selection. Appendix C specifies AUM training for 40 epochs with the 80th percentile of fake-class margins.

Our historical run used BYOL, a fixed radius of 0.65, one seed, and LowBudgetAUM for acquisition and for the final training set. The released code divides a 100-image round into two 50-image updates. Noise dropout was off. The reference fit was linear for 500 epochs. The dashboard evaluates other classifiers on exactly the same retained labels. Plain ProbCover at radius 0.85 is a separate selection history.

## Matched diagnosis

Freeze each of the 20 archived NPC acquisitions per condition. Compare the original outer AUM mask, no filtering, and Netta's [released CrossValidation implementation](https://github.com/nettashafir/active_learning_with_label_noise/blob/733651bb0943a96392895103eb2ffc4e99a7c7d1/deep-al/pycls/lnl/CrossValidation.py) as the final filter. It trains three logistic classifiers, one on each shuffled third, and requires at least two to agree with the observed label. All three predictions are made for every image. The detector sees only observed labels. No withheld labels, relabeling, test-set tuning or extra annotations enter the decision. Use clean labels afterwards for the error audit and clean test accuracy. These are paired diagnostics of the last filter within the same selected images. The test leaves any earlier effects of AUM on acquisition in place.

At 1,000 labels and 50% noise, 502 observed labels were correct. The boundary between rejected and retained AUM values lies above 4.139 and at or below 4.207. The median AUM among correctly labeled samples was 2.55. Only 18 passed, all correct but representing 9 out of 50 classes. With 50 test images per class this caps a prototype classifier at 18%. CV kept 477 covering 33 observed classes, including 472 correct examples. Global accuracy was 15.92% with AUM, 50.20% with CV and 51.64% with all labels.

At 20% noise and 400 labels, AUM kept 116, including 114 of 335 correct labels. At 1,000 it kept 705, including 704 of 831 correct labels. Global lagged the all-label readout by 14.92 pp at 400 and 0.36 pp at 1,000.

| Symmetric noise | Global with AUM | Three-fold CV | All labels | CV wins vs AUM | All wins vs AUM |
|---|---:|---:|---:|---:|---:|
| 20% | 67.57 | 67.46 | 70.14 | 10/20 | 16/20 |
| 30% | 51.53 | 60.21 | 61.82 | 18/20 | 20/20 |
| 40% | 31.39 | 51.02 | 52.18 | 19/20 | 19/20 |
| 50% | 22.01 | 48.23 | 49.54 | 18/20 | 20/20 |

Mean clean test accuracy, in percent, over all 20 nested budgets. The result identifies excessive rejection as a sufficient cause of a large loss. It cannot isolate why the threshold rises, the effect of BYOL versus DINOv2, the best radius or the performance of a new CV acquisition history. A follow-up should use CrossValidation both inside NPC and for its final filter, keeping BYOL, the radius, noise vectors and other settings fixed first. Compare AUM with selection-only dropout in a separate arm.

## Reproduction

Use the existing validated bank cache and the original transforms produced by the class metric study. Put the reference snapshot directories clean and sym20 through sym50 from imagenet50_covsplit_20261208/npc_reference inside cache. Each needs npc/config_record.json and the corresponding npc/fits/*/fit_inputs.npz files. Place the pinned release's pycls/lnl/CrossValidation.py in cache. Run `python audit.py` with scikit-learn 1.10.0. The archived AUM masks reproduce all 300 Local, Global and 1NN accuracies. Each successful replay writes paired.csv. The dashboard copy is npc_image50_filter.csv. No external source files or private arrays are redistributed.
