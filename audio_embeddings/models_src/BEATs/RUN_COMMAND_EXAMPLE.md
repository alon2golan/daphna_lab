# ESC-50 / BEATs: feature extraction and AL sweep

Full command sequence for the cluster. Paths follow
`audio_embeddings/configs/esc50/beats_al_hps_sweep.yaml` (which inherits
`ssast_al_hps_sweep.yaml` -> `ssast_all_methods_sweep.yaml`), except that the
provenance JSON lives directly under `models_src/BEATs/`. Run from the repo root.

```bash
cd /cs/labs/daphna/yael.bs444/projects/daphna_lab
source .venv-audio/bin/activate

P=/cs/labs/daphna/yael.bs444/projects/daphna_lab/audio_embeddings
ESC=$P/data/datasets/ESC-50
CFG=audio_embeddings/configs/esc50/beats_al_hps_sweep.yaml

# 1. Manifest (skip if $ESC/esc50.jsonl already exists)
python -m audio_embeddings manifest --dataset esc50 --root $ESC --output $ESC/esc50.jsonl

# 2. Pack audio. This writes $ESC/audio_index.json, the path the config's audio_index expects.
#    Skip if that file already exists.
python -m audio_embeddings pack-audio --manifest $ESC/esc50.jsonl --output $ESC --batch-size 500

# 3. BEATs extraction array (one task per archive).
#    --preprocessing-config makes the cache's preprocessing_id match the run's.
python -m audio_embeddings extract-array \
  --preprocessing-config $CFG \
  --manifest $ESC/esc50.jsonl \
  --audio-index $ESC/audio_index.json \
  --model beats \
  --checkpoint $P/models_src/BEATs/ckpts/BEATs_iter3_plus_AS2M.pt \
  --checkpoint-metadata $P/models_src/BEATs/beats_pretrained.provenance.json \
  --output $P/features/esc50-beats \
  --job-dir /cs/labs/daphna/yael.bs444/slurm/esc50-beats-extract \
  --batch-size 32 --device cuda --gres gg:g0 \
  --temporary-root /tmp/yael.bs444/audio-extract \
  --activate /cs/labs/daphna/yael.bs444/projects/daphna_lab/.venv-audio/bin/activate \
  --working-directory /cs/labs/daphna/yael.bs444/projects/daphna_lab

EXTRACT_JOB=$(sbatch --parsable /cs/labs/daphna/yael.bs444/slurm/esc50-beats-extract/audio-extract-array.sh)

# 4. Finalize. This writes $P/features/esc50-beats/feature_cache, the path the config's feature_cache expects.
cat > /cs/labs/daphna/yael.bs444/slurm/finalize-esc50-beats.sh <<'EOF'
#!/bin/bash
set -euo pipefail
cd /cs/labs/daphna/yael.bs444/projects/daphna_lab
source .venv-audio/bin/activate
P=/cs/labs/daphna/yael.bs444/projects/daphna_lab/audio_embeddings
python -m audio_embeddings finalize-extract \
  --manifest $P/data/datasets/ESC-50/esc50.jsonl \
  --audio-index $P/data/datasets/ESC-50/audio_index.json \
  --output $P/features/esc50-beats
EOF
FINALIZE_JOB=$(sbatch --parsable --dependency="afterok:${EXTRACT_JOB}" \
  /cs/labs/daphna/yael.bs444/slurm/finalize-esc50-beats.sh)

# 5. AL sweep array, started only after finalize succeeds
python -m audio_embeddings sweep --config $CFG \
  --job-dir /cs/labs/daphna/yael.bs444/slurm/esc50-beats-al-hps \
  --dependency "afterok:${FINALIZE_JOB}" --submit

# 6. Once every array task has finished: cross-run graphs
python -m audio_embeddings summarize --base-dir /cs/labs/daphna/yael.bs444/outputs/esc50-beats
```

## What the sweep runs

`beats_al_hps_sweep.yaml` inherits the job list from `ssast_al_hps_sweep.yaml`,
which gives 29 jobs:

- **Linear probe:** random, uncertainty, min_margin and max_entropy (each with
  warm start 1, 5 or 10), core_set and typiclust (`l2` and `identity` features),
  probcover (delta 0.10, 0.25 or 0.50) and max_herding (sigma 0.10, 0.25 or 0.50).
- **Two methods are not linear probe:**
  - BALD runs as `frozen_representation` (an MLP head with dropout 0.2). A linear
    probe has dropout 0, so its MC-dropout passes would all be identical.
  - CLS-AL is not in this sweep, because it only works in `fine_tune` mode.

## Before submitting

- The provenance JSON (`models_src/BEATs/beats_pretrained.provenance.json`, which
  `beats_al_hps_sweep.yaml` also points to) must contain `evaluation_audio_excluded: true`.
- Run step 5 without `--submit` first. That writes the `job-NNNN.yaml` files and
  the array script to the job dir so you can look them over.
- This config has no `validation:` block, so `select-hps` won't work on these
  runs because it needs `val_*` columns. `summarize` works.

# Comparisons: linear probe vs. fine-tuning vs. FSD50K-fine-tuned linear probe

These steps assume steps 1-5 above have finished, so the ESC-50 manifest, `audio_index.json`
and the BEATs feature cache exist. All three variants use the same folds, seeds and
budgets, and each writes to its own output directory:

| Variant | Config | Output |
|---|---|---|
| A. Linear probe (done above) | `configs/esc50/beats_al_hps_sweep.yaml` | `outputs/esc50-beats` |
| B. Full fine-tuning on ESC-50 at every AL round | `configs/esc50/beats_finetune_sweep.yaml` | `outputs/esc50-beats-finetune` |
| C. BEATs fine-tuned on FSD50K (no ESC-50 overlap), then linear probe | `configs/finetune/beats_fsd50k_source.yaml` + `configs/esc50/beats_ftfsd50k_al_sweep.yaml` | `outputs/esc50-beats-ftfsd50k` |

```bash
cd /cs/labs/daphna/yael.bs444/projects/daphna_lab
source .venv-audio/bin/activate

P=/cs/labs/daphna/yael.bs444/projects/daphna_lab/audio_embeddings
ESC=$P/data/datasets/ESC-50
FSD=$P/data/datasets/FSD50K
SL=/cs/labs/daphna/yael.bs444/slurm
CK=/cs/labs/daphna/yael.bs444/checkpoints/beats-finetune-source
```

## B. Fine-tuning on ESC-50 (10 jobs, one per method including CLS-AL)

No new extraction is needed. Each job re-encodes the pool from the ESC-50 archives
(`audio_index`) every round. The inherited feature cache is only used for validation and
the full-label reference.

```bash
python -m audio_embeddings sweep \
  --config audio_embeddings/configs/esc50/beats_finetune_sweep.yaml \
  --job-dir $SL/esc50-beats-finetune --submit
```

The fine-tune settings are: encoder learning rate `1e-5`, batch size 16 and a linear head
(BALD uses the `[512]` head with dropout 0.2). Each job runs 5 folds x 5 seeds x 10 budgets
with full BEATs training, so it can exceed the 72 h limit. The runs are resumable: if an
array task hits the time limit, resubmit that task with
`sbatch --array=<idx> $SL/esc50-beats-finetune/<array script>.sh`. Don't edit the config
between submissions, because a config change makes the resume state incompatible.

## C. FSD50K source fine-tuning, then the ESC-50 linear-probe sweep

```bash
# C1. Download and lay out FSD50K (~31 GB of archives + ~34 GB extracted), then build its manifest
python -I audio_embeddings/data/datasets/FSD50K/prepare.py --delete-archives
python -m audio_embeddings manifest --dataset fsd50k --root $FSD --output $FSD/fsd50k.jsonl

# C2. Fine-tune BEATs on FSD50K train+val. ESC-50 rows are dropped by Freesound ID and audio hash.
cat > $SL/finetune-beats-fsd50k.sh <<'EOF'
#!/bin/bash
#SBATCH --time=72:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --gres=gg:g0
#SBATCH --output=/cs/labs/daphna/yael.bs444/slurm/finetune-beats-fsd50k-%j.out
set -euo pipefail
cd /cs/labs/daphna/yael.bs444/projects/daphna_lab
source .venv-audio/bin/activate
python -m audio_embeddings finetune-source \
  --config audio_embeddings/configs/finetune/beats_fsd50k_source.yaml --device cuda
EOF
sbatch $SL/finetune-beats-fsd50k.sh
# There is no mid-run resume: a crashed run restarts from the base checkpoint.

# C3. After it finishes: check the excluded overlap, then point a stable symlink at the hashed output dir
FT_DIR=$(ls -dt $CK/beats-ft-fsd50k-*/ | head -1)
grep -A3 excluded_overlap $FT_DIR/provenance.json
ln -sfn ${FT_DIR%/} $CK/beats-ft-fsd50k

# C4. Extract ESC-50 features with the fine-tuned checkpoint (the extract guard re-checks the overlap)
python -m audio_embeddings extract-array \
  --preprocessing-config audio_embeddings/configs/esc50/beats_ftfsd50k_al_sweep.yaml \
  --manifest $ESC/esc50.jsonl \
  --audio-index $ESC/audio_index.json \
  --model beats \
  --checkpoint $CK/beats-ft-fsd50k/beats_finetuned.pt \
  --checkpoint-metadata $CK/beats-ft-fsd50k/provenance.json \
  --output $P/features/esc50-beats-ftfsd50k \
  --job-dir $SL/esc50-beats-ftfsd50k-extract \
  --batch-size 32 --device cuda --gres gg:g0 \
  --temporary-root /tmp/yael.bs444/audio-extract \
  --activate /cs/labs/daphna/yael.bs444/projects/daphna_lab/.venv-audio/bin/activate \
  --working-directory /cs/labs/daphna/yael.bs444/projects/daphna_lab

EXTRACT_JOB=$(sbatch --parsable $SL/esc50-beats-ftfsd50k-extract/audio-extract-array.sh)

cat > $SL/finalize-esc50-beats-ftfsd50k.sh <<'EOF'
#!/bin/bash
set -euo pipefail
cd /cs/labs/daphna/yael.bs444/projects/daphna_lab
source .venv-audio/bin/activate
P=/cs/labs/daphna/yael.bs444/projects/daphna_lab/audio_embeddings
python -m audio_embeddings finalize-extract \
  --manifest $P/data/datasets/ESC-50/esc50.jsonl \
  --audio-index $P/data/datasets/ESC-50/audio_index.json \
  --output $P/features/esc50-beats-ftfsd50k
EOF
FINALIZE_JOB=$(sbatch --parsable --dependency="afterok:${EXTRACT_JOB}" \
  $SL/finalize-esc50-beats-ftfsd50k.sh)

# C5. Same 29-job AL sweep as the linear-probe baseline, on the FSD50K-tuned features
python -m audio_embeddings sweep \
  --config audio_embeddings/configs/esc50/beats_ftfsd50k_al_sweep.yaml \
  --job-dir $SL/esc50-beats-ftfsd50k-al-hps \
  --dependency "afterok:${FINALIZE_JOB}" --submit
```

## Comparison graphs

Each variant gets its own summary, and one combined summary goes over all ESC-50 runs.
In the combined summary, lines are labeled `method / adaptation`, and FSD50K-tuned runs as
`method / beats+ft:fsd50k / linearprob`.

```bash
O=/cs/labs/daphna/yael.bs444/outputs
python -m audio_embeddings summarize --base-dir $O/esc50-beats
python -m audio_embeddings summarize --base-dir $O/esc50-beats-finetune
python -m audio_embeddings summarize --base-dir $O/esc50-beats-ftfsd50k

python -m audio_embeddings summarize --base-dir $O --recursive --label-setting single \
  --output $O/summaries/esc50-beats-lp-vs-ft-vs-fsd50k --metric accuracy macro_f1
```

The combined figure plots every HP variant from A and C (29 lines each) next to B's 10.
Add `--include-incomplete` to see B before all of its runs have finished.
