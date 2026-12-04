# Dataset comparison

This file compares the datasets that `run-al` supports. The rules for each dataset (task, split protocol, label field, class vocabulary, graphed metrics) are in [`data/registry.py`](../registry.py). The metric code is in [`evaluation/metrics.py`](../../evaluation/metrics.py) and [`evaluation/dcase_metrics.py`](../../evaluation/dcase_metrics.py).

## Datasets

| Dataset (`dataset.name`) | Task | Size | Classes | Split protocol | Purpose |
|---|---|---|---|---|---|
| **ESC-50** (`esc50`) | Multiclass | 2,000 clips × 5 s (40 per class) | 50 | 5 folds, leave one fold out | Environmental sound classification. It is small and balanced, so it is the main AL benchmark. Clips from the same Freesound source stay in one fold. |
| **UrbanSound8K** (`us8k`) | Multiclass | 8,732 clips, ≤ 4 s each | 10 (fixed) | 10 official folds, leave one fold out | Urban sound classification. The classes are imbalanced and the dataset is mid-sized. |
| **Speech Commands v2** (`ks2`) | Multiclass | 105,829 clips × 1 s from 2,618 speakers (~85k pool) | 35 words (fixed) | Official train (pool), validation (dev) and test | Keyword spotting. Speech is a different domain from the other datasets, and the pool is large enough to need the blocked N×N code. The validation holdout keeps each speaker's clips together. |
| **DCASE 2016 Task 1** (`dcase2016-1`) | Multiclass | 1,170 recordings × 30 s (78 per scene) | 15 scenes | 4 official folds, chosen with `folds:` and split by recording location | Acoustic scene classification: the task is to name the place a recording comes from, not the sound event in it. |
| **FSD50K** (`fsd50k`) | Multilabel | 51,197 clips, 0.3–30 s: 40,966 dev (train ≈ 36.8k pool, val ≈ 4.2k) and 10,231 eval | 200 (AudioSet ontology) | Official train (pool), val (dev) and eval (test) | Large-vocabulary sound event tagging. It is the main multilabel benchmark and the only multilabel dataset with an official dev split, which is used to tune thresholds. |
| **AS-20K** (`as20k`) | Multilabel | AudioSet balanced train (~20k clips × 10 s) as the pool and AudioSet eval (~20k) as the test set. The exact count depends on how many YouTube clips could be downloaded. | 527 | Official splits | The standard AudioSet benchmark for SSAST and BEATs. It has the most classes and the sparsest labels. |
| **DCASE 2016 Task 4** (`dcase2016-4`) | Multilabel, plus segment metrics | Depends on the metadata you supply. Recordings are cut into non-overlapping 10 s windows. | Labels seen in the pool | Folds chosen with `folds:` | Event tagging with onset and offset times, so it can also be scored with segment-level DCASE metrics. |

Notes:

- ESC-50, UrbanSound8K, Speech Commands v2, DCASE 2016 Task 1 and FSD50K each have a folder here with a `prepare.py` that downloads the release and checks it. AS-20K and DCASE Task 4 have no such folder, so you must supply their metadata yourself.
- The code's "Task 4" reads TUT recordings with event onset and offset times (source namespace `tut2016:`). That matches TUT Sound Events 2016, which DCASE 2016 published as Task 3. The official DCASE 2016 Task 4 is CHiME-Home domestic audio tagging. Check which data you mean before reporting results under the Task 4 name.
- ESC-50, UrbanSound8K and DCASE Task 1 rotate a held-out fold, so each seed gives k results. Speech Commands v2, FSD50K and AS-20K have one fixed test split.

## Metrics

### Notation

| Symbol | Meaning |
|---|---|
| N | Number of test samples. |
| C | Number of classes. |
| n | Index of a sample, from 1 to N. |
| c | Index of a class, from 1 to C. |
| yₙ | True label of sample n. In the multiclass case it is one class index. In the multilabel case it is a binary vector y_{n,c} ∈ {0, 1}, with 1 when class c is present. |
| pₙ, p_{n,c} | The model's predicted probabilities for sample n: softmax outputs in the multiclass case, independent sigmoid outputs in the multilabel case. p_{n,c} is the score for class c. |
| ŷₙ | Predicted label. In the multiclass case ŷₙ = argmaxₖ p_{n,k}. In the multilabel case ŷ_{n,c} = 1[p_{n,c} ≥ t_c]. |
| t_c | Decision threshold for class c (multilabel only). See [Thresholds](#thresholds). |
| 1[·] | Indicator: 1 if the condition holds, otherwise 0. |
| TP_c | True positives for class c: samples where class c is both predicted and true. |
| FP_c | False positives for class c: samples where class c is predicted but not true. |
| FN_c | False negatives for class c: samples where class c is true but not predicted. |
| ΣTP, ΣFP, ΣFN | The counts summed over all classes (used for micro averages). |
| P_k, R_k | Precision and recall when the top k samples, ranked by p_{·,c}, are counted as positive. P_k = TP / (TP + FP) and R_k = TP / (TP + FN) at that cutoff. R₀ = 0. |

"Macro" means compute the metric per class and then take the unweighted mean, so every class counts the same. "Micro" means pool the TP/FP/FN counts over all classes first and then compute the metric once, so frequent classes count more.

### Multiclass metrics

The graphed metrics are `mAP`, `accuracy`, `macro_f1` and `balanced_accuracy`.

- **Accuracy** is the fraction of samples whose top-scoring class is correct:
  `accuracy = (1/N) · Σₙ 1[ŷₙ = yₙ]`
- **Balanced accuracy** is the mean per-class recall. Unlike accuracy, it is not dominated by large classes:
  `balanced_accuracy = (1/C) · Σ_c Recall_c`, where `Recall_c = TP_c / (TP_c + FN_c)`
- **Macro F1** (also stored as `F1`) is the mean of the per-class F1 scores (each the harmonic mean of precision and recall):
  `macro_f1 = (1/C) · Σ_c F1_c`, where `F1_c = 2·TP_c / (2·TP_c + FP_c + FN_c)`
  A class whose F1 would divide by zero scores 0 (`zero_division=0`).
- **mAP** (also `macro_ap`) is computed as in the multilabel case below, with yₙ turned into a one-hot vector and scored against the softmax probabilities. It measures how well each class's scores rank its positives above its negatives, regardless of the argmax decision.

### Multilabel metrics

The graphed metrics are `mAP`, `micro_f1` and `macro_f1`.

- **mAP** (also `macro_ap`) is the mean of the per-class average precision:
  `AP_c = Σₖ (R_k − R_{k−1}) · P_k`
  The sum runs over all cutoffs k in the ranking of the test samples by p_{·,c}. This is sklearn's step-wise AP, without interpolation.
  `mAP = (1/|C⁺|) · Σ_{c ∈ C⁺} AP_c`
  C⁺ is the set of classes with at least one positive in the test set. Classes with no positives are skipped because their AP is undefined. mAP needs no threshold.
- **Micro F1** pools the counts over all (sample, class) pairs:
  `micro_f1 = 2·ΣTP / (2·ΣTP + ΣFP + ΣFN)`
- **Macro F1** is `(1/C) · Σ_c F1_c`, using the same `F1_c` as in the multiclass case with the thresholded predictions ŷ_{n,c}.
- These values are recorded but not graphed:
  - `per_class_ap`: AP_c for each class, or null for classes with no test positives.
  - `per_class_support`: the number of test positives per class, Σₙ y_{n,c}.
  - `class_coverage`: |C⁺| / C, the fraction of classes that have at least one positive in the test set.

#### Thresholds

The F1 metrics need a binary prediction per class, ŷ_{n,c} = 1[p_{n,c} ≥ t_c]. When a dev or validation split exists (FSD50K `val`, or a `validation:` block), each t_c is chosen separately to maximize F1_c on that split, searching the grid {0.05, 0.10, …, 0.95}. Without such a split, t_c = 0.5 (or `objective.threshold`). The test set is never used to choose thresholds.

### Segment metrics (DCASE 2016 Task 4 only)

The graphed metrics are `segment_er` and `segment_f_score`, computed with `sed_eval.sound_event.SegmentBasedMetrics` on 1-second segments.

Notation for this section:

| Symbol | Meaning |
|---|---|
| k | Index of a 1-second segment, over all recordings. |
| N_k | Number of event classes active in the reference annotation during segment k. |
| TP_k, FP_k, FN_k | Counts over classes within segment k: active in both the reference and the prediction, only in the prediction, or only in the reference. |
| S_k | Substitutions: one class missed and a different class wrongly reported. `S_k = min(FN_k, FP_k)` |
| D_k | Deletions: missed classes that are left over after substitutions are counted. `D_k = max(0, FN_k − FP_k)` |
| I_k | Insertions: wrong classes that are left over after substitutions are counted. `I_k = max(0, FP_k − FN_k)` |

- **Segment error rate.** Lower is better. 0 is perfect, and the value can be above 1 when there are many insertions.
  `segment_er = (Σ_k S_k + Σ_k D_k + Σ_k I_k) / Σ_k N_k`
- **Segment F-score** is micro F1 over all (segment, class) pairs:
  `segment_f_score = 2·Σ_k TP_k / (2·Σ_k TP_k + Σ_k FP_k + Σ_k FN_k)`

Limitation: the model predicts one set of tags per 10-second window, and each predicted tag is treated as active for that whole window. These metrics therefore measure tagging at the segment level, not event timing.

### Which metric to use for comparisons

mAP is computed for every dataset and needs no threshold, so it is the metric to use when comparing across datasets. By default, `select-hps` chooses settings on `val_mAP`. Multilabel F1 depends on the chosen thresholds, so F1 measured on the validation split is optimistic.
