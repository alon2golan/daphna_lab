# Which image should be uncertain?

## Diagnostic and proposal

We use the historical Calibrated margin selector as the acquisition parent. The label we receive is for image i, but the score weights the uncertainty of the images j that i would represent. Compare that with weighting the image we will actually label. In batches ending at 500 through 1,400 with the same classifier at each reveal, clean ImageNet50 centers had mean uncertainty 0.383. The mean of their contributing targets was 0.713, using the actual gains as weights. Even before multiplying by uncertainty it was 0.504. An average of 69.7% of each winning center's gain came from targets more uncertain than the center itself. This is retrospective and cannot prove the cause of a classifier difference.

Use the same kernel, immediate support, first 100, labels, batch size, fitting subset, calibration, ties and evaluation as [Calibrated margin](CONSENSUS.md). Retain all labeled images. With the same calibrated top-two uncertainty u=1−p1+p2 and m_j the running squared graph overlap, choose i to maximize

    G_i = sum_j [K_ij − b_j]_+ W_ij / (1 + m_j).

The only change is where the uncertainty enters. The parent uses W_ij=u_j. The primary arm, Shared uncertainty, uses sqrt(u_i u_j). It is symmetric, keeps the same scale whenever the two agree and vanishes if either is completely certain. It is the geometric mean of the pair's two possible uncertainty weights. The control, Center uncertainty, uses u_i only. These new weights depend on i as well as j. They cannot be described as a target-only omega. They factor into one multiplier per candidate and one per target, so no extra dense matrix is needed. The target factor divided by 1+m_j uses the existing rounding to five decimals. Multiply the resulting sum by the candidate factor in float64. Both factors start at one. The classifier refreshes after 100, 200, …, 1,900 labels. Support and coverage refresh immediately on each selection.

Freeze the two variants before testing. Replay the 2,000-image acquisition parent for clean CIFAR-100 BYOL and SimCLR, their paired fixed human labels, and clean ImageNet50 BYOL. Validate the full clean vector before indexing CIFAR labels and always evaluate using clean test targets. Collect cosine 1NN through 2,000 labels and the original matched CPU MLP at all 14 early budgets through 1,400. Report strict wins vs the acquisition parent, and the upper envelope of MaxHerding, both U-Herding implementations and all previously measured fixed ProbCover controls. Use one rule across the three banks. Seek at least 12 strict wins and +0.50 percentage point on each bank under the same evaluator, with a positive change over the acquisition parent. Expand to synthetic noise if the screen succeeds or human gains repeat on both banks. No validation or test labels enter selection. The split, noise assignments and seed are the same as the previous exploratory experiments.

## Locked follow-up on synthetic noise

The primary rule, Center and target, reached 13/14 wins on each fixed human-label bank under cosine 1NN. On clean 1NN it did poorly on ImageNet50, and on CIFAR-100N adding NPC to the comparator removed most of the advantage. Before scoring any new synthetic labels, test the same acquisition code and unchanged parameters on symmetric 20% and 50% on all three banks with the [existing paired controls](SCARCE_NOISE.md). Repeat the calibrated parent prefix checks, retain the official human controls separately, and verify those human prefixes in full. Include every 100-label step through 1,400 for cosine 1NN and the three matched MLP checkpoints (400, 800 and 1,400). Preserve the ImageNet50 U-Herding replay and archive distinction. Per head require positive mean gain vs the calibrated parent and the strongest paper reference, and at least 12/14 1NN or 2/3 MLP wins vs the strongest per bank and rate, to expand this rule across the remaining synthetic noise grid. Keep the two heads separate and include AUM-filtered NPC as a further 1NN check.

## Results on the full pools

The four main findings are separate.

* Under the MLP, Center only won 24/28 (+0.799 percentage points) over the strongest reference on the two clean CIFAR banks, but 2/14 (−0.614) on ImageNet50. This rules out a general win. The changes vs the matched Calibrated margin parent were +0.423, +0.161 and −0.229 respectively.
* With clean 1NN, Center only won 12/42 (−0.626) and Center and target 20/42 (−0.265). They change where the model asks for labels, and neither retains the original clean 1NN advantage.
* Center and target performed well on fixed human CIFAR-100N with 1NN. It won 26/28 (+0.985) vs the three reference families and 24/28 (+0.506) vs its parent. Including NPC with AUM filtering in the comparison reduces this to 4/28 (−3.522). An NPC comparison with its own training head is a different experiment.
* On CIFAR-100N with the MLP both won 20/28 against the strongest of the three. Center and target gained +0.442 and Center only +0.531. All these comparisons use the same observed labels per image and an unchanged seed-zero evaluation protocol.

| Clean bank | Center and target, 1NN | Center and target, MLP | Center only, 1NN | Center only, MLP |
|---|---:|---:|---:|---:|
| CIFAR-100 BYOL | 5/14 −0.076 | 10/14 +0.385 | 5/14 −0.368 | 11/14 +0.533 |
| CIFAR-100 SimCLR | 11/14 +0.569 | 12/14 +0.956 | 6/14 +0.166 | 13/14 +1.065 |
| ImageNet50 BYOL | 4/14 −1.289 | 4/14 −0.303 | 1/14 −1.677 | 2/14 −0.614 |

Each cell reports strict wins at 100–1,400 with the average gain over the strongest of the three reference families at the same budget. The strongest can vary by head. See **coverherding ablation → Uncertainty weights → Center vs. target → Scorecard** for all four groups and the per-method controls.

### What changed in the selected sets?

At 1,400 clean labels the two weighting rules changed 525 and 714 images on CIFAR-100 BYOL, 450 and 601 on SimCLR, and 763 and 872 on ImageNet50 relative to the parent. In batches ending at 500 through 1,400 on ImageNet50, the parent selections were among the 13 nearest neighbors of 24.06 images on average. This fell to 18.59 and 18.28 in the new runs. Under the same parent teacher, those choices were slightly less uncertain (0.354 and 0.344 vs 0.383). The two arms' own acquisition teachers rated their selections at 0.767 and 0.814 on the longer 300–1,400 window. These comparisons are descriptive. Each arm learns from a different history. The common-teacher analysis excludes candidates already labeled in the parent, shown in endpoint_comparison.csv. The two teachers frequently disagree, motivating the [two-round study](TEMPORAL_MARGIN.md).

[U-Herding](https://arxiv.org/pdf/2412.20644#page=4) weights the coverage of each target by its model uncertainty. This experiment changes which end of a candidate–target pair supplies the uncertainty, conditional on the shared kernel and support correction. It does not establish novelty of geometric weighting.

## Reproducing the acquisition and scores

Use the same pinned data, 1NN controls, CPU classifier and Python environment from [the calibration study](CONSENSUS.md). The calibrated training routine and underlying study module are verified against the parent source digests. The only device substitution for the classifier is CPU. The two projections of uncertainty do not use test examples or their labels. The first 100 selected images also match exactly on all synthetic and human conditions. The CPU MLP for the two human arms reuses identical full histories at 400, 800 and 1,400 in the synthetic report.

```sh
set -e
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for bank in byol simclr imagenet50; do
    python endpoint_diagnostic.py "$bank"
    python endpoint.py "$bank" clean
    if [ "$bank" != imagenet50 ]; then python endpoint.py "$bank" cifar100n; fi
done
python endpoint.py lock
python scarce_score.py endpoint score
python endpoint_profile.py
for bank in byol simclr imagenet50; do
    for m in shared_unc center_unc; do python scarce_score.py endpoint "$bank" "$m" 0 1; done
done
python scarce_score.py endpoint mlp
python test_endpoint.py
for bank in byol simclr imagenet50; do
    for c in sym20 sym50; do python endpoint_noise.py "$bank" "$c"; done
done
python endpoint_noise.py lock
python endpoint_noise_score.py score
for bank in byol simclr imagenet50; do python endpoint_noise_score.py "$bank"; done
python endpoint_noise_score.py mlp
```

The profile scripts use predictions from the local calibration cache. Rerun the parent training paths to populate that cache as needed. All reported acquisition orders, prefix records and per-budget scores are archived without copying image data or the calibration cache.

### Label access

The acquisition classifier fits and calibrates only with already observed labels. The separate evaluation MLP uses all acquired labels for fitting, and selects its checkpoint on the lab's held-out clean validation split under the same protocol for every arm. Those validation labels do not influence the selection of training images. Both evaluators use the original clean test targets. These results are conditional on the fixed split, features and one seed. Repeated observations of the same test set make the study exploratory.

## Synthetic follow-up result

The same Center and target rule was compared to the original calibration-based weight and to the strongest of the three reference families at every checkpoint. The rates use one fixed draw each.

| Bank | 1NN, symmetric 20% | 1NN, symmetric 50% | MLP, symmetric 20% | MLP, symmetric 50% |
|---|---:|---:|---:|---:|
| CIFAR-100 BYOL | 7/14 −0.161 | 3/14 −0.577 | 2/3 +0.500 | 2/3 +0.487 |
| CIFAR-100 SimCLR | 13/14 +0.766 | 0/14 −0.973 | 3/3 +0.697 | 0/3 −1.380 |
| ImageNet50 BYOL | 0/14 −0.709 | 12/14 +0.243 | 1/3 +0.173 | 1/3 −1.373 |

The 300-epoch MLP wins 12/18 (+0.336) against the calibrated parent, 16/18 (+2.064) against MaxHerding and 9/18 (−0.149) against the strongest of the three families. 1NN wins 18/84 (−0.299) against the parent, 35/84 (−0.235) against the strongest of three and 15/84 (−6.758) when adding NPC. The rule did not qualify for a larger synthetic study. Select 20% or 50% symmetric noise under **Uncertainty weights** for the plots and paired scorecard. The MLP has only three matched budgets at each rate. On ImageNet50 50%, the published U-Herding replay diverges from its archive from 800 labels onward. The stronger result at each budget enters the 1NN envelope and the replay alone supplies matched MLP histories.
