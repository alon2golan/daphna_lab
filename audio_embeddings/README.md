# Audio embeddings

This package creates dataset manifests, extracts audio embeddings, and runs audio active-learning experiments with SSAST and BEATs. Acquisition strategies live in `acquisition/` and consume global IDs plus the feature geometry supplied by the caller. Implementations are organized under `data/`, `models/`, `training/`, `evaluation/`, and `extraction/`; the package CLI and standalone AL command remain the user-facing entry points. `scan/` remains separate. Install audio dependencies in their own environment. Dataset audio, checkpoints, caches, and outputs should stay outside Git.

## Environment and checkpoints

Requires Python 3.10 or newer. Create the environment from the repository root:

```powershell
py -m venv .venv-audio
.venv-audio\Scripts\Activate.ps1
python -m pip install -r audio_embeddings\requirements.txt
```

The main base-models supported are BEATs and SSAST.
BEATs and SSAST source code is vendored under `audio_embeddings/models_src/` and selected automatically by their adapters. The adapters accept `--model-source` only when you intentionally want to point at another source checkout. BEATs uses its official checkpoint configuration and strict state-dict loading. SSAST uses the source-required `timm==0.4.5`, official ASTModel loader, and validates encoder key coverage. The ESC-50 configs point to the repository's included `BEATs_iter3_plus_AS2M.pt` and `SSAST-Base-Frame-400.pth` checkpoints; the SSAST frame checkpoint is adapted by the official ASTModel to the configured input shape. Each config still requires a provenance JSON describing the checkpoint and confirming held-out evaluation audio exclusion before a run can start. If a checkpoint's pretraining overlap cannot be established, do not mark that field as true. For CLAP use a compatible official LAION CLAP non-fusion checkpoint; for PANNs use a compatible official Cnn14 checkpoint. No checkpoint is downloaded implicitly.

Install the SSAST-pinned timm version when using SSAST:
```powershell
python -m pip install timm==0.4.5
```
SSAST and BEATs experiments require `model.checkpoint_metadata` pointing to a JSON object with `source`, `pretraining_data`, `license`, `evaluation_audio_excluded: true`, and `supervised_finetuning: false`. These fields are copied into immutable `run.json`; the last two are checked before extraction starts.

Compact audio batches use `.tar.zst` archives and require `zstandard` (included in `requirements.txt`). Keep dataset archives, feature caches, and run outputs outside ordinary Git history. Use approved shared storage or Git LFS for remote transfer; compression savings depend on the source audio codec.

## Manifest format

Manifests are UTF-8 JSON Lines, one sample per row. Required fields are `sample_id`, `audio_path` (nullable for unavailable source audio), `dataset`, `dataset_version`, `labels` (native scalar/object/list), and `split`. Dataset-specific metadata such as `fold`, `speaker_id`, `source_video_id`, and clip timestamps is retained on each row. IDs must be unique. Paths may be absolute or relative to the current working directory.

Build manifests with `python -m audio_embeddings manifest --dataset NAME --root DATA_ROOT --output PATH`. 
Supported dataset names include `fsd50k`, `urbansound8k`, `esc50`, `as20k`, DCASE 2016 Task 1 and Task 4 aliases, and Speech Commands v2 (`ks2`, also `speech_commands_v2`). The CLI accepts the exact aliases listed by `python -m audio_embeddings manifest --help`.

Examples:

```powershell
python -m audio_embeddings manifest --dataset fsd50k --root D:\datasets\FSD50K --output D:\manifests\fsd50k.jsonl
python -m audio_embeddings manifest --dataset urbansound8k --root D:\datasets\UrbanSound8K --output D:\manifests\urbansound8k.jsonl
python -m audio_embeddings manifest --dataset esc50 --root D:\datasets\ESC-50 --output D:\manifests\esc50.jsonl
python -m audio_embeddings manifest --dataset as20k --root D:\datasets\AudioSetAudio --metadata D:\datasets\AudioSetMetadata --output D:\manifests\as20k.jsonl
python -m audio_embeddings manifest --dataset ks2 --root D:\datasets\speech_commands_v2 --output D:\manifests\ks2.jsonl
```

To download the official release files and lay them out for these commands, use the `prepare.py` script in each dataset's folder. Each folder's `README.md` covers the source, checksums, layout and exact manifest command: `data/datasets/{DCASE-2016-1,FSD50K,UrbanSound8K,speech_commands_v2}/`. Note two differences: Speech Commands uses `speech_commands_v0.02/` as its `--root`, and DCASE needs `--metadata metadata/dcase2016_task1.csv`.

FSD50K expects `ground_truth/dev.csv`, `ground_truth/eval.csv`, and extracted dev/eval audio directories; the builder also recognizes the dataset's `FSD50K.ground_truth`, `FSD50K.dev_audio`, and `FSD50K.eval_audio` directory names. It reads the official `split` column in `dev.csv` as train/validation and labels `eval.csv` as evaluation, preserving both label names and hierarchical `mids`. When `FSD50K.metadata/{dev,eval}_clips_info_FSD50K.json` exists, per-clip license values are retained. UrbanSound8K expects `metadata/UrbanSound8K.csv` and `audio/foldN/`. ESC-50 expects `meta/esc50.csv` and `audio/`. AudioSet metadata requires `balanced_train_segments.csv`, `eval_segments.csv`, and `class_labels_indices.csv`; audio is expected as `<split-folder>/<video>_<start>_<end>.wav`. The `as20k` command uses balanced training segments as the AL pool and evaluation segments as held-out test.

DCASE aliases `dcase`, `dcase2016`, and Task 1 spellings (`dcase2016_1`, `dcase20161`, including hyphenated equivalents) mean **DCASE 2016 Task 1: TUT Acoustic Scenes**, a multiclass task. Its normalized metadata CSV requires `recording_id,audio_path,scene,fold`; optional `official_split` or `split` values are retained. Use `dcase2016_4`, `dcase20164`, or explicit hyphenated equivalents only for **Task 4**, the multilabel sound event tagging task. Task 4 metadata uses `recording_id,audio_path,scene,fold,event_class,onset,offset`, one event per row. Provide `official_split` (or `split`) as `development`/`evaluation` when available. Supply `duration_seconds` whenever audio is unavailable so empty windows remain represented. Task 4 manifests use non-overlapping 10-second windows, multi-label targets, and relative event boundaries. Audio paths may be absolute or relative to `--root`.

For the local DCASE 2016 Task 1 release layout, metadata generation, audio preparation, extraction, and AL sweep commands, see [the DCASE 2016 Task 1 workflow](docs/dcase2016_1.md).

Speech Commands expects the extracted version root with `validation_list.txt` and `testing_list.txt`. Those official lists define validation and test; remaining WAV files are train. The manifest keeps the 35 native keyword classes and speaker IDs.

## Extract

```powershell
python -m audio_embeddings extract --manifest D:\manifests\esc50.jsonl --model beats --checkpoint D:\checkpoints\BEATs_iter3_plus_AS2M.pt --batch-size 16 --device cuda:0 --output D:\audio-embeddings
python -m audio_embeddings extract --manifest D:\manifests\esc50.jsonl --model clap --checkpoint D:\checkpoints\630k-audioset-best.pt --device cuda:0 --output D:\audio-embeddings
python -m audio_embeddings extract --manifest D:\manifests\esc50.jsonl --model panns --checkpoint D:\checkpoints\Cnn14_mAP=0.431.pth --device cuda:0 --output D:\audio-embeddings
```

BEATs and SSAST source code is discovered in the vendored `models_src/` tree by default; pass `--model-source` only when using another source checkout. SSAST extraction also requires `--checkpoint-metadata` with the provenance JSON described above.

### Compact audio batches and SLURM extraction

Package audio into independent compressed archives before submitting extraction. The default archive has up to 500 samples; `extraction.batch_size` is a separate model-memory setting and defaults to 16. Each extraction task expands one archive into a temporary directory, processes it in model batches, saves its output, validates it, and removes the expanded temporary files. The compressed archives remain for retries.

```bash
python -m audio_embeddings manifest \
  --dataset esc50 --root /shared/datasets/ESC-50 \
  --output /shared/audio/esc50/esc50.jsonl

python -m audio_embeddings pack-audio \
  --manifest /shared/audio/esc50/esc50.jsonl \
  --output /shared/audio/esc50/compact --batch-size 500

python -m audio_embeddings extract-array \
  --manifest /data/datasets/ESC-50/esc50.jsonl \
  --audio-index /data/datasets/ESC-50/audio_index.json \
  --model ssast \
  --checkpoint /models_src/SSAST/pretrained_model/SSAST-Base-Frame-400.pth \
  --checkpoint-metadata /models_src/SSAST/pretrained_model/ssast_pretrained.provenance.json \
  --output /features/esc50-ssast \
  --job-dir /slurm/esc50-ssast-extract \
  --batch-size 16 --device cuda \
  --temporary-root /scratch/audio-extract \
  --activate /.venv-audio/bin/activate \
  --working-directory /cs/labs/daphna/yael.bs444/projects/daphna_lab/audio_embeddings

EXTRACT_JOB=$(sbatch --parsable /shared/audio/slurm/esc50-ssast-extract/audio-extract-array.sh)

cat > /shared/audio/slurm/finalize-esc50-ssast.sh <<'EOF'
#!/bin/bash
set -euo pipefail
cd /shared/projects/daphna_lab
source /shared/envs/audio/bin/activate
python -m audio_embeddings finalize-extract \
  --manifest /shared/audio/esc50/esc50.jsonl \
  --audio-index /shared/audio/esc50/compact/audio_index.json \
  --output /shared/audio/features/esc50-ssast
EOF
FINALIZE_JOB=$(sbatch --parsable --dependency="afterok:${EXTRACT_JOB}" \
  /shared/audio/slurm/finalize-esc50-ssast.sh)
```

All paths in an extraction array must be visible on every participating node. Each task writes a separate archive result. Use a fresh extraction output directory when changing the checkpoint, source, preprocessing, device, or model batch size. If some tasks fail, resubmit those array indices; do not finalize until all indexed archives have valid outputs. After successful finalization, the feature cache is at `/shared/audio/features/esc50-ssast/feature_cache`.

Frozen-representation and linear-probe AL jobs consume that cache and do not expand audio. Fine-tuning still needs audio paths: the all-method example below expands its archives to the configured temporary root for the `cls_al` job, retains them during training, and removes them after successful completion. Keep compressed archives until the workflow has completed and you no longer need retry input.

`run-al` reads `device` from YAML (`cpu`, `cuda`, or `cuda:<index>`). Override it for one invocation with `--device`, for example:

```powershell
python -m audio_embeddings run-al --config audio_embeddings\configs\urbansound8k\ssast_smoke.yaml --device cuda:0
```

### Datasets supported by `run-al`

`dataset.name` is looked up in the dataset registry (`data/registry.py`). The registry decides the split protocol, the task, how labels are read from the manifest, the class list, and which metrics the plots show. Aliases are listed in parentheses.

| `dataset.name` | Protocol | Task | Label from manifest | Classes | Graphed metrics |
|---|---|---|---|---|---|
| `esc50` | folds 1–5, leave one fold out | single-label | `labels.target` | labels seen in the pool | mAP, accuracy, macro_f1, balanced_accuracy |
| `urbansound8k` (`us8k`) | official folds 1–10, leave one fold out | single-label | `labels.class_name` | 10, fixed (classID order) | same as ESC-50 |
| `speech_commands_v2` (`ks2`) | official train (pool) / validation (dev) / test | single-label | keyword string | 35, fixed | same as ESC-50 |
| `fsd50k` | official train (pool) / val (dev) / evaluation (test) | multi-label | label-name list | 200 from `vocabulary.csv` | mAP, micro_f1, macro_f1 |
| `as20k` (`audioset`) | balanced train (pool) / evaluation | multi-label | `mid` list | 527 from `dataset.class_names_file` | mAP, micro_f1, macro_f1 |
| DCASE 2016 Task 1 (`dcase2016-1`, …) | configured `folds:` | single-label | scene | labels seen in the pool | same as ESC-50 |
| DCASE 2016 Task 4 (`dcase2016-4`, …) | configured `folds:` | multi-label | event list | labels seen in the pool | mAP, micro_f1, macro_f1, segment_er, segment_f_score |

- Multi-label thresholds are tuned on the dev split when one exists (FSD50K `val`). Otherwise they are 0.5.
- `dataset.classes` or `dataset.class_names_file` replace the registry's class list.
- For FSD50K, `vocabulary.csv` (header-less `index,label,mid`) is found automatically at `FSD50K.ground_truth/vocabulary.csv` next to the audio folder. Set `dataset.vocabulary_file` to use another path.
- Official-split datasets accept `dataset.pool_splits`, `dataset.development_splits` and `dataset.evaluation_splits` overrides.

Ready configs: `configs/urbansound8k/`, `configs/speech_commands_v2/` and `configs/fsd50k/` each hold:
- `base_ssast.yaml` and `base_beats.yaml`: full runs;
- `ssast_smoke.yaml`: 1 seed, 2 budgets, linear probe, random + ProbCover. Run this first;
- `ssast_al_hps_sweep.yaml`: the ESC-50 sweep matrix applied to that dataset.

For example:

```bash
python -m audio_embeddings run-al --config audio_embeddings/configs/urbansound8k/ssast_smoke.yaml
python -m audio_embeddings sweep --config audio_embeddings/configs/fsd50k/ssast_al_hps_sweep.yaml \
  --job-dir /shared/audio/slurm/fsd50k-ssast-hps --dependency "afterok:${FINALIZE_JOB}" --submit
```

Each dataset folder's `README.md` covers download, layout and the manifest command: `data/datasets/{UrbanSound8K,speech_commands_v2,FSD50K}/`.

### SSAST frontend per dataset

By default SSAST reads one 10.24-second window as 1024 fbank frames, with time stride 2 and AudioSet normalization. These settings were fixed in the past. Now they are `preprocessing:` options, so a dataset can follow its SSAST paper recipe:

| Option | Default | Purpose |
|---|---|---|
| `preprocessing.window_seconds` | `10.24` | Waveform window length. Longer clips are split into windows; the embedding is the window mean. |
| `preprocessing.input_frames` | `window_seconds × 100` | Fbank frames given to the model (`input_tdim`). The fbank is zero-padded or cropped to this length *after* it is computed, as in the official dataloader. The pretrained positional embedding is cut or interpolated to match. |
| `preprocessing.patch_layout` | from checkpoint | `frame` (128×2 patches, e.g. `SSAST-Base-Frame-400.pth`) or `patch` (16×16 patches, e.g. `SSAST-Base-Patch-400.pth`). Read from the checkpoint's patch-embedding shape; set it only to assert the layout, a mismatch is an error. |
| `preprocessing.patch_tstride` | `2` (frame), `10` (patch) | Time stride of the patches. For frame patches `1` gives overlapping patches, as in the paper's fine-tuning recipes; patch strides go from 1 to 16. |
| `preprocessing.patch_fstride` | `128` (frame), `10` (patch) | Frequency stride; frame patches always span all 128 mel bins. The patch default 10×10 is the official SSAST fine-tuning setting. |
| `preprocessing.norm_mean`, `norm_std` | `-4.2677393`, `4.5689974` | Fbank normalization: `(fbank - mean) / (2 × std)`. |
| `preprocessing.remove_dc` | `false` | Subtract each clip's waveform mean before the fbank, as the official dataloader does. |

Speech Commands configs use the paper recipe from `models_src/SSAST/src/finetune/speechcommands_v2_35/run_sc.sh`: `window_seconds: 1.0`, `input_frames: 128`, `patch_tstride: 1`, `norm_mean: -6.845978`, `norm_std: 5.5654526`, `remove_dc: true`. That recipe's training-time augmentations (mixup, SpecAugment, noise) don't apply to cached frozen features. BEATs Speech Commands configs use `window_seconds: 1.0` and ignore the SSAST-only keys.

A patch checkpoint needs no config change: the adapter builds the 16×16 model and records `patch_layout` and `patch_fstride` in the cache's `run.json`. `finetune-source` supports frame checkpoints only. A checkpoint file that is an HTML page (a failed Dropbox/OneDrive download; `torch.load` reports "Unsupported operand 60") is rejected with a message to download it again.

All other datasets keep the defaults, so their preprocessing IDs and score rows are unchanged. Changing `models/adapters.py` changes `adapter_sha256`, though, so feature caches built before this change must be rebuilt (`run-al` refuses them with "different model adapter implementation").

Extraction must use the same `preprocessing:` block as the run, or `run-al` rejects the cache at `preprocessing_id`. Pass the run config to `extract` / `extract-array`:

```bash
python -m audio_embeddings extract-array --preprocessing-config audio_embeddings/configs/speech_commands_v2/base_ssast.yaml \
  --manifest ... --audio-index ... --model ssast --checkpoint ... --checkpoint-metadata ... --output ... --job-dir ...
```

Ready ESC-50 configs are sweeps in `audio_embeddings/configs/esc50/`: `ssast_al_hps_sweep.yaml` / `beats_al_hps_sweep.yaml` (linear probe, every method and its acquisition settings), `*_finetune_sweep.yaml` (whole encoder fine-tuned every round, including `cls_al`), `*_low_budget_finetune_sweep.yaml` (the same fine-tuning at 2–10 labels per class in steps of 1, `initial_random_count` = number of classes, L2 geometry, Core-set on current features; UrbanSound8K has the same pair) and `*_ftfsd50k_al_sweep.yaml` (linear probe on an FSD50K `finetune-source` checkpoint). Expand them with `sweep`; `models_src/{SSAST,BEATs}/RUN_COMMAND_EXAMPLE.md` give the full cluster commands. Edit the manifest, checkpoint/provenance, and output paths for your machine. `min_margin` aliases `margin`, and `max_entropy` aliases `entropy`. CLS-AL requires `fine_tune`; in the linear-probe sweeps BALD uses `frozen_representation` (it needs a dropout head) and the other methods use `linearprob`. Percent budgets are cumulative global pool query counts.

### Acquisition geometry

Selectors do not normalize features or read labels. The ESC-50 base configs explicitly set `acquisition.feature_transform: l2`; use `identity` to retain raw encoder geometry. CoreSet uses squared Euclidean farthest-first distance, ProbCover uses Euclidean radius `delta`, and MaxHerding uses an RBF kernel with bandwidth `sigma` (`delta` remains accepted as a compatibility alias). TypiClust follows the official implementation (`deep-al/pycls/al/typiclust.py` in github.com/avihu111/TypiClust, Hacohen et al., ICML 2022). Each round it runs k-means over the labeled + unlabeled pool into `min(|L| + B, acquisition.typiclust_max_clusters)` clusters: `KMeans` for at most 50 clusters, otherwise `MiniBatchKMeans`. The cap defaults to the official 500. Clusters of 5 or fewer points are dropped, and the rest are ordered by fewest labeled members, then largest size. Pick `i` takes the most typical unlabeled member of cluster `i mod #clusters`. Typicality is `1 / (mean squared L2 distance to min(20, m // 2) nearest unlabeled members + 1e-5)`, as in the official faiss code (the paper's Eq. 4 states plain Euclidean distance). k-means is seeded, and clustering uses pool rows only. The run config records `typiclust_max_clusters`, so official-TypiClust runs never share a run directory with earlier ones. `typiclust_old` is the deprecated pre-2026-12-23 variant, kept only to reproduce earlier runs: it clusters only the candidates into B clusters, ignores the labeled set and takes one pick per cluster.

Each run gets a configuration-derived subdirectory. `embeddings.npz` contains aligned `sample_ids` and a float32 `embeddings` matrix; `samples.jsonl` contains labels/splits in the exact same row order; `failures.json` records unavailable or unreadable samples. `run.json` records checkpoint SHA-256, manifest SHA-256, model and adapter identity, device, channel handling, sample rate, pooling/window policy, embedding dimension, and runtime versions. Re-running the same manifest/checkpoint/settings resumes missing samples. A different manifest, checkpoint, model, batch size, or device creates a separate run.

The AL runner writes per-seed/fold `scores.csv`, setting-aware aggregate `score_summary.csv` and `score_summary.md`, and task-specific metric plots with uncertainty bars and low-budget panels. State and result files are replaced atomically. Fine-tuning saves resumable model, optimizer, RNG, and progress state every five epochs and at each completed AL budget. Resume state is checked against the manifest, pretrained checkpoint, task, configuration, fold, seed, and method. By default the runner also fits a full-pool frozen-classifier reference (`report_full_label_reference: true`); these rows are marked `full_label_supervised_reference` and kept separate from AL methods. Disable it when a full-pool reference is not needed.

ProbCover accepts a positive configured `acquisition.delta`, or `acquisition.delta: auto`. Automatic selection reuses the deep_al representation-space heuristic, using seeded k-means pseudo-labels, a purity curve, and its inflection point; the selected radius and runtime are included in sampler scores and run metadata. The heuristic sees **only the current fold's pool rows** (labeled plus candidates), never test or development rows; `delta_selection_row_count` in the score row records how many rows it used.

`acquisition.tune_delta: true` instead follows the paper's own heuristic (Yehuda et al., NeurIPS 2022, Sec. 3.2). k-means with k = number of classes gives pseudo-labels on the pool rows, and the chosen radius is the largest `delta` for which at least 95% of the balls `B_delta(x)` are pure, meaning every point in the ball shares `x`'s pseudo-label. The search runs on a 0.01 grid; the paper gives no grid. The radius is recomputed every round from the current pool rows only (labeled plus candidates), with a fixed k-means seed. It replaces the configured `delta`/`deltas` with a single setting, reported as `delta=tuned`, while each score row records the actual radius in `delta`. With `tune_delta` false or absent, the configured `delta`/`deltas` (or `auto`) behave as before.

### Large pools: blocked computation and batch sizes

Speech Commands (about 85k pool rows) and FSD50K (about 37k) are too large for dense N×N matrices. No pool is subsampled; every N×N computation is split into row blocks instead. Each option below is set in the experiment YAML.

| Option | Default | Purpose |
|---|---|---|
| `acquisition.block_size` | `4096` | Rows per block for every distance computation. ProbCover builds a sparse edge list (`d(x,y) <= delta`) from blocks; Core-set computes its labeled-distance minimum in blocks; TypiClust uses a blocked top-k inside large clusters. Pools of at most `block_size` rows use a single block. |
| `acquisition.kernel_memory_gb` | `8` | MaxHerding keeps the float32 N×N kernel in memory when N²×4 bytes fits (about N ≤ 46k at 8 GB). Above that it recomputes kernel rows block by block at each greedy step: exact, but about B times more compute. On nodes with enough RAM, raise it (about 30 for Speech Commands) to keep the kernel dense. |
| `training.predict_batch_size` | `65536` | Rows per `predict` call on cached features (pool, dev and test). |
| `training.micro_batch_size` | `training.batch_size` | `fine_tune` mode only: clips per forward/backward pass. Gradients are accumulated so one optimizer step still covers `training.batch_size` clips (the loss is the same full-batch mean). Lower it (e.g. 4) when fine-tuning runs out of GPU memory. |
| `training.reset_each_round` | `false` | `fine_tune` only: every AL round fine-tunes again from the pretrained checkpoint on all labels so far. Uncertainty methods then score the pool with the previous round's model (trained on exactly the current labels) instead of training a second time. CLS-AL's EMA shadows (f_L, f_S) reset with the model: they start as copies of the freshly reset model and follow it by EMA once per epoch (`cls_alpha_long`, `cls_alpha_short`). Geometric selectors are stateless and always read the cached pretrained features. With `false` the model and the shadows keep training from round to round. |
| `acquisition.geometry_features` | `pretrained` | `pretrained`: geometric selectors use the cached pretrained features (after `feature_transform`). `current` (`fine_tune` only): each round re-encodes the pool with the current fine-tuned encoder, as Core-set's paper does with the trained network; the first round has no labels and uses the pretrained features. A string applies to every geometric method; a mapping such as `{core_set: current}` names methods, the rest stay `pretrained`. With `reset_each_round` it uses the previous round's model; without it, the model trains once more before selecting, as uncertainty methods do. |
| `training.feature_normalize` | `none` | `frozen_representation`/`linearprob` only: normalize the head's input features. `l2` gives unit-norm rows; `standardize` subtracts the mean and divides by the std of the labeled rows the head is fitted on (never pool, dev or test rows). It is part of the head, so prediction applies the same transform. Separate from `acquisition.feature_transform`, which only changes what geometric selectors see. |
| `training.optimizer`, `training.betas` | `adamw`, `[0.9, 0.999]` | `fine_tune` only: `adamw` or `adam` (the official SSAST recipe uses `adam`, betas `[0.95, 0.999]`, `weight_decay: 5.0e-7`). |
| `training.lr_scheduler` | none | `fine_tune` only: `{start, step, decay}` is SSAST's per-epoch MultiStepLR (rate × `decay` at epochs `start`, `start+step`, ...). |
| `training.head_layernorm` | `false` | `fine_tune` only: put a LayerNorm before the head, as SSAST's `mlp_head` (LayerNorm + Linear). |
| `training.spec_augment` | none | `fine_tune` with SSAST only: `{freqm, timem, noise}`, the official SSAST training augmentation (SpecAugment masks, then uniform noise and a ±10-frame roll). |
| `extraction.batch_size` | `16` | Clips per model batch when extracting features and when re-encoding the pool in `fine_tune` mode. |
| `extraction.num_workers` | `2` | DataLoader workers that load and resample audio while the GPU encodes (`fine_tune` mode). `0` loads audio in the main process. The results are identical either way. |

All blocked samplers select exactly the IDs the dense code selected; `tests/test_sampler_blocked.py` checks this.

Costs that remain for large pools:
- ProbCover memory grows with the number of graph edges, so a large `delta` on 85k rows can need several GB.
- TypiClust runs k-means over the whole labeled + unlabeled pool every round (`n_init=10` up to 50 clusters, `MiniBatchKMeans` above that).
- `fine_tune` mode re-encodes the whole pool from audio in every round.

```yaml
acquisition:
  block_size: 4096
  kernel_memory_gb: 8
training:
  predict_batch_size: 65536
extraction:
  batch_size: 32
  num_workers: 4
```

For SLURM arrays, add a `sweep` mapping to the experiment YAML with either a `grid` of dotted config keys to cross or a `jobs` list of explicit dotted-key overrides. Use `jobs` when methods need different valid adaptation modes. Run `python -m audio_embeddings sweep --config <config.yaml> --job-dir <external-dir> --dependency "afterok:<finalize-job-id>" --submit` to submit an array that starts only after feature finalization succeeds. `sweep.slurm` accepts SBATCH resources plus optional `working_directory` and environment `activate` script. Every generated job config records its sweep index and parameter values. Sweep arrays run independent AL configurations; they do not shard extraction.

### End-to-end ESC-50 / SSAST five-method linear-probe sweep

The example config [ssast_linearprobe_five_methods_sweep.yaml](configs/esc50/ssast_linearprobe_five_methods_sweep.yaml) creates five independent linear-probe jobs for MaxHerding, ProbCover, Margin, Uncertainty, and TypiClust. All five jobs read the same finalized SSAST feature cache, manifest, seeds, folds, and budgets. Since they use linear probes, they do not expand the audio archives. Update the shared paths inherited from the all-method config and provide accurate checkpoint provenance before submitting.

After the manifest, compact archives, and SSAST feature cache are prepared as shown above, submit the AL array dependent on extraction finalization:

```bash
python -m audio_embeddings sweep \
  --config audio_embeddings/configs/esc50/ssast_linearprobe_five_methods_sweep.yaml \
  --job-dir /shared/audio/slurm/esc50-ssast-five-methods \
  --dependency "afterok:${FINALIZE_JOB}" --submit
```

For the complete method set, use [ssast_all_methods_sweep.yaml](configs/esc50/ssast_all_methods_sweep.yaml) with the same command and a distinct `--job-dir`. It submits ten configured selectors: `random`, `uncertainty`, `min_margin`, `max_entropy`, `bald`, `core_set`, `probcover`, `max_herding`, `typiclust`, and `cls_al`. `least_confidence` aliases `uncertainty`; `margin` and `entropy` alias `min_margin` and `max_entropy`. The all-method config uses linear probes where supported, a dropout-enabled frozen-representation head for BALD, and fine-tuning for CLS-AL. The CLS-AL job expands compressed audio temporarily and removes expanded files after successful completion. Each sweep job writes to a distinct configuration-derived run directory. Use `seeds: [42, 43, 44, 45, 46]` and all five folds for a comparable ESC-50 evaluation; reduce them only for a smoke run.

### Cross-run summary graphs

`summarize` collects every finished run under a base directory, for example a sweep's `output:`, and draws one learning-curve figure per (dataset, backbone, metric):

```bash
python -m audio_embeddings summarize --base-dir /cs/labs/daphna/yael.bs444/outputs/esc50-ssast-al-hps
python -m audio_embeddings summarize --base-dir /shared/outputs --recursive --label-setting multi --output /shared/summaries/multi
python -m audio_embeddings summarize --base-dir /shared/outputs/esc50-ssast --metric accuracy mAP --include-incomplete
```

**Which runs count:**
- A run directory is a direct child of `--base-dir` named `<dataset>-<backbone>-<12 hex>`. With `--recursive`, it can sit at any depth.
- `feature_cache/` and `checkpoints/` are never searched.
- A run counts only if its `run.json` is an experiment record. Extraction metadata is ignored.
- Rows come from `scores.jsonl`, or from `scores.csv` when the JSONL is missing.
- Rows whose `method` is not listed in `run.json` are dropped, with a warning.

**What gets plotted:**
- One line per (method, adaptation, delta, `hp`). `hp` is the run's `sweep_job.parameters`, without the keys that only repeat the method or adaptation.
- Each line is the mean over seeds and folds, with a ±1 standard-error band (std / √runs; the CSVs keep both `_std` and `_sem`). The x-axis is mean actual queries, so percent and count budgets can share a figure.
- The full-label reference is a dashed line.
- If two run directories have the same setting, their seeds and folds are pooled. A duplicate (fold, seed, budget) row across them is an error that names both directories.
- `segment_er` is drawn with an inverted y-axis.

**Top-k lines (`--top-k K`):** a sweep can put dozens of lines on one figure. With `--top-k K`, each figure keeps only the K best lines for its own metric, plus every `random` line as the baseline. Lines are ranked by the mean of the metric over all their budgets (the area under the learning curve, one weight per budget), and lower is better for `segment_er`. The figure is saved as `summary_<dataset>_<backbone>_<metric>_top<K>.png`, so it can sit next to the full figure in the same output directory. `report.md` lists the kept lines with their rank and score. The CSVs always hold every line.

```bash
python -m audio_embeddings summarize --base-dir /cs/labs/daphna/yael.bs444/outputs/esc50-beats --top-k 5
```

**Best configuration of one method (`--select METHOD --by METRIC`):** this ranks every configuration of METHOD, meaning every line of that method (adaptation, delta/sigma, swept hp, backbone, fine-tune source). It uses the same score as `--top-k`: the mean of METRIC over budgets. The winner's run directory is copied unchanged to `<output>/<METHOD>_<METRIC>_best/<run-dir name>/`. If the configuration's seeds are spread over several run directories, all of them are copied.
- `best_selection.json` in that folder holds the full ranking, with each configuration's score, hp and source run directories. `report.md` names the winner.
- If every configuration has exactly the same learning curve, the command fails with "all configs returned the same stats".
- If only some configurations tie for the best score, the first by line key is kept, with a warning.
- Method aliases work (`margin` means `min_margin`). The runs must come from one dataset.
- `--recursive` never enters `*_best` folders, so the copies are not counted twice. Pass the folder as `--base-dir` to plot the winner on its own.

```bash
python -m audio_embeddings summarize --base-dir /cs/labs/daphna/yael.bs444/outputs/esc50-beats \
  --select max_herding --by accuracy
# -> outputs/esc50-beats/summary/max_herding_accuracy_best/esc50-beats-<hash>/ (for example sigma=0.5)
```

**Metrics:**
- Single-label runs: mAP, accuracy, macro_f1, balanced_accuracy.
- Multi-label runs: mAP, micro_f1, macro_f1, plus `segment_er` and `segment_f_score` when present.
- `--metric` picks the metrics instead.
- The label setting comes from each run's objective. If runs mix settings, pass `--label-setting single|multi`; runs of the other setting are then skipped.

**Options:**
- `--include-incomplete` also graphs runs without `run.json` (still running or crashed). They are marked `[incomplete]` in the legend.
- When `hp_selection.csv` (from `select-hps`) is in the base directory, only the selected setting of each method is drawn.

**Outputs** go to `--output`, by default `BASE_DIR/summary/`, which must be outside the repository:
- `summary_<dataset>_<backbone>_<metric>.png`;
- `combined_scores.csv`: all rows, plus `run_dir` and `hp`;
- `combined_summary.csv`;
- `report.md`: runs included and skipped, with reasons, and all warnings.

Rows from a `finetune-source` checkpoint get their own line, labeled `<backbone>+ft:<source datasets>`.

### Leak-free hyperparameter selection (`validation:` and `select-hps`)

Settings are chosen on a validation set and never on the test fold or split. Add a `validation:` block to the run config:

```yaml
validation:
  source: auto        # auto | holdout | official
  fraction: 0.1       # holdout only: share of the pool held out
  min_per_class: 2    # holdout only: at least this many rows per class
  seed: 0             # holdout only
```

- `official` uses the dataset's development split (FSD50K `val`, Speech Commands `validation`). `holdout` draws a subset from each outer fold's pool. `auto` uses `official` when the fold has a development split, and `holdout` otherwise (ESC-50, UrbanSound8K, DCASE).
- The holdout is drawn per outer fold, so it never contains that fold's test rows. It is removed from the pool **before budgets are resolved**, so percent budgets and the full-label reference refer to the remaining pool.
- Single-label holdouts are stratified: each class gives `max(min_per_class, round(fraction × class size))` rows. Multi-label holdouts first cover every class `min_per_class` times, then fill up to `fraction`.
- Rows that share a source recording stay on the same side: ESC-50 / UrbanSound8K `source_id`, DCASE recording prefix (`a001_…`), Speech Commands speaker. Every class keeps at least one pool group, so the class list does not change.
- The holdout depends only on (seed, fold, pool), so all runs of a sweep hold out the same rows. `run.json` records its size and a SHA-256 of its sample IDs per fold.
- Multi-label thresholds are tuned on the validation set. This gives DCASE Task 4 a development set. Validation F1 is therefore optimistic; selection uses mAP by default.
- Without a `validation:` block the folds are unchanged, and existing configs reproduce their rows exactly.

**New score columns** (every row, including the full-label reference):

| Column | Meaning |
|---|---|
| `val_<metric>` | The same model's metrics on the validation set (when the fold has one). |
| `validation_source` | `holdout`, `official`, or empty without a `validation:` block. |
| `validation_samples_scored` | Validation rows with embeddings. |
| `hp` | JSON of the run's `sweep_job.parameters` (`{}` when not swept). |
| `finetune_datasets` | Source datasets of a `finetune-source` checkpoint (only for such runs). |

**Selection.** After a sweep finishes:

```bash
python -m audio_embeddings select-hps --base-dir /cs/labs/daphna/yael.bs444/outputs/esc50-ssast-al-hps
python -m audio_embeddings summarize  --base-dir /cs/labs/daphna/yael.bs444/outputs/esc50-ssast-al-hps
```

- Runs are found exactly as by `summarize` (`--recursive`, `--include-incomplete`, `--label-setting` behave the same).
- For each (dataset, backbone, fine-tune source, adaptation, method) **and each outer fold**, every setting is scored. A setting is the swept `hp` plus the ProbCover/MaxHerding `delta`. Its score is the area under its validation learning curve: the mean over budgets of the seed-mean `val_<metric>`. The best setting is chosen; ties go to the lexicographically first. Each fold's test result therefore comes from a choice made on that fold's validation set (a nested estimate).
- `--metric` sets the validation metric (default: the dataset's first graphed metric, `mAP`). `segment_er` is minimized.
- Settings are compared only on the budgets they all have; the report warns when some are missing.

Outputs go to `--output`, by default the base directory itself, so a following `summarize` draws only the chosen settings:
- `hp_selection.csv`: per method and fold, the chosen `hp`, `delta_label`, one `param:<key>` column per swept variable, the selection metric and its validation score;
- `hp_selected_scores.csv`: test metrics of the chosen settings, mean, std and SEM over folds and seeds per budget. **These are the numbers to report**;
- `hp_selected_rows.csv`: the chosen settings' raw rows;
- `hp_grid.csv`: every setting, with its validation area and a `test_<metric>_mean_diagnostic_only` column;
- `hp_selection.md`: the same table, with warnings.

### Fine-tuning on a source dataset (`finetune-source`)

This fine-tunes the SSAST or BEATs encoder with labels from a *source* dataset (for example FSD50K). The resulting checkpoint can then be used for AL runs on other *target* datasets. A guard proves that no target audio was in the fine-tuning data.

```yaml
# source.yaml
model:
  name: ssast
  checkpoint: /.../SSAST-Base-Frame-400.pth
  checkpoint_metadata: /.../ssast_pretrained.provenance.json   # must be self-supervised
sources:
  - dataset: fsd50k
    manifest: /.../fsd50k.jsonl
    splits: [train, val]            # required; evaluation splits are refused
    audio_index: /.../audio_index.json   # optional: expand packed archives
exclude_targets:                    # manifests whose audio must not be trained on
  - /.../esc50.jsonl
  - /.../urbansound8k.jsonl
  # or {dataset: esc50, manifest: ...} when rows lack a recognizable "dataset" field
overlap_policy: exclude             # exclude (drop overlapping source rows) | fail (abort)
training: {epochs: 10, learning_rate: 1.0e-5, batch_size: 16}
device: cuda
output: /cs/labs/daphna/yael.bs444/checkpoints/ssast-ft
```

```bash
python -m audio_embeddings finetune-source --config audio_embeddings/configs/finetune/ssast_fsd50k_source.yaml --device cuda:0
```

`configs/finetune/ssast_fsd50k_source.yaml` is a ready config: FSD50K train+val, with ESC-50 and UrbanSound8K excluded. These datasets overlap in practice. In the local manifests, 425 FSD50K dev clips share a Freesound recording with ESC-50 and 334 with UrbanSound8K, and ESC-50 and UrbanSound8K share 94 recordings with each other.

**Overlap guard.** ESC-50, UrbanSound8K and FSD50K all come from Freesound and can contain the same recordings, so dataset names prove nothing. Two checks are used:
1. Namespaced source-recording IDs from the registry (`DatasetSpec.source_fn`): `freesound:<id>` for ESC-50 `source_id`, UrbanSound8K `fsID` and FSD50K `clip_id`; `youtube:<id>` for AS-20K; `speechcommands:<file>`; `tut2016:<recording>`.
2. A SHA-256 of every audio file, which catches byte-identical files even when the metadata is wrong. It is cached per manifest in `<manifest>.audio_sha256.json`, keyed by the manifest digest. Rows whose audio is not on disk are counted as unchecked.

**Training.** One head covers all sources. It is multi-label when any source is (classes are prefixed `<dataset>:` when there are several sources). The loop is the `fine_tune` loop, run over every kept row. SSAST must use the default frontend (10.24 s, 1024 frames, stride 2), because the encoder is saved in its pretraining layout. With `audio_index`, every archive holding a kept row is expanded under `temporary_audio_root` for the whole run (FSD50K dev is about 23 GB uncompressed) and deleted at the end. There is no mid-run resume yet: a crashed run restarts from the base checkpoint.

**Output** `<output>/<model>-ft-<sources>-<hash>/`:
- `ssast_finetuned.pth` (the base checkpoint with `module.v.*` replaced) or `beats_finetuned.pt` (`{"cfg", "model"}`). The adapters load both unchanged;
- `provenance.json`: `supervised_finetuning: true`, `finetune_datasets` (dataset, version, manifest SHA-256, splits, samples used), `excluded_overlap` per target (`source_ids` / `audio_hashes` counts), `source_id_sha256`, `audio_hash_sha256`, `base_checkpoint_sha256` and the base provenance;
- `finetune_ids.json`: every used source ID and audio hash, so a target can be checked later without the source data;
- `finetune_config.json`, `finetune.log`.

**Guard in `run-al` and `extract`.** Point `model.checkpoint` / `model.checkpoint_metadata` at these files.
- `supervised_finetuning: false` behaves as before.
- `supervised_finetuning: true` needs a non-empty `finetune_datasets`, and a `finetune_ids.json` that matches its digests (a tampered file is refused).
- The target manifest's IDs and hashes are re-checked against `finetune_ids.json`. **Any overlap refuses the run**, whether or not that target was in `exclude_targets`.
- A checkpoint fine-tuned on the target dataset itself is refused.
- `run.json` gets a `finetune_guard` report. Every score row gets `finetune_datasets`, and `summarize` labels the line `<backbone>+ft:<datasets>`.

### Tests

Unit tests run on CPU with synthetic data, from the repository root:

```powershell
python -m pip install pytest
python -m pytest audio_embeddings/tests -q
```

They cover:
- the registry against one manifest row per dataset;
- the equivalence of blocked and dense samplers;
- `summarize` on a synthetic output tree;
- a stubbed-extraction `run_experiment` for each new dataset, and with a validation holdout;
- the SSAST frontend options (`test_ssast_frontend.py`);
- the validation holdout and `select-hps`; corrupting test columns leaves the selection unchanged (`test_validation_hps.py`);
- `finetune-source` with a tiny stand-in encoder: overlap exclusion by ID and by audio hash, `fail` policy, the `run-al` guard, and a tampered `finetune_ids.json` (`test_finetune_source.py`).

Audio loading and resampling use torchaudio only. Audio is converted to mono by channel averaging and resampled with `torchaudio.functional.resample`. BEATs uses 16 kHz; CLAP uses its official 48 kHz waveform embedding API; PANNs uses the official 32 kHz inference embedding. These adapters use non-overlapping ten-second windows and zero-pad the last short window. SSAST uses 16 kHz and the official 128-bin Kaldi log-mel filterbank, SSAST normalization constants (-4.2677393 mean, 4.5689974 standard deviation with the official x2 scale), and by default exactly 1024 frames/10.24 seconds (see "SSAST frontend per dataset" for the per-dataset options). SSAST uses the official fine-tuning pooling (`ft_avgtok`): the mean of the patch-token outputs, excluding the CLS token(s), which SSAST pretraining never trains. Feature caches made before this change used the CLS tokens and are stale. DCASE rows are cropped to their start/end boundaries before feature computation.

## Evaluation and licensing

Extraction does not train or tune a model. Downstream evaluation must use each manifest's `split`/`fold` protocol and must keep evaluation data held out. Task 1 uses multiclass scene metrics. Task 4 mAP and segment ER/F-score are measured from 10-second window tags; thresholded tags are expanded over each window for `sed_eval` at one-second resolution, so these predictions do not support event-timing F-score. FSD50K per-clip license metadata is retained when present; check the source license for every dataset and model checkpoint. AudioSet uses YouTube source segments and may have unavailable audio; failures are recorded without changing its split assignment.

ssast_pretrained.provenance.json is a small JSON sidecar that records where the checkpoint came from and what data or training it involved. It does not contain model weights. For SSAST, extraction requires these fields:

{
  "source": "Official SSAST repository and checkpoint name or URL",
  "pretraining_data": "Datasets used for pretraining, as documented by the source",
  "license": "Checkpoint or source license",
  "evaluation_audio_excluded": true,
  "supervised_finetuning": false
}

The last two values are checked before SSAST extraction and in `run-al`: held-out evaluation audio must be excluded. A supervised fine-tuned checkpoint (`supervised_finetuning: true`) is accepted only if `finetune-source` created it: its provenance must list `finetune_datasets`, and the target manifest must share no source ID or audio hash with `finetune_ids.json` (see "Fine-tuning on a source dataset"). Only set evaluation_audio_excluded to true when the checkpoint documentation supports that claim. The JSON is supplied with --checkpoint-metadata and copied into run.json for experiment records. The validation is in `training/trainer_al.py` (`_validate_provenance`) and `data/overlap.py`.

For BEATs, the repository’s config also points to a provenance JSON (for example, beats_pretrained.provenance.json). Use the same five fields and provide the path through model.checkpoint_metadata in your config. The checkpoint itself comes from the official BEATs model links in the vendored BEATs README ([models_src/BEATs/README.md](models_src/BEATs/README.md)). Choose the pre-trained model link that matches the checkpoint you intend to use, such as BEATs_iter3_plus_AS2M.pt; the documentation distinguishes these from AudioSet fine-tuned checkpoints. Record the actual checkpoint variant and source link in source, its documented pretraining data in pretraining_data, and the applicable license in license.

One distinction: the current extraction code requires and validates this metadata only for SSAST. BEATs metadata is optional during direct extraction, but the experiment configs and README expect it for BEATs runs too. Don’t claim evaluation audio was excluded or that supervised fine-tuning was absent unless the checkpoint’s documentation establishes it. If either is uncertain, check the source/model card or ask the checkpoint provider before using those claims.
