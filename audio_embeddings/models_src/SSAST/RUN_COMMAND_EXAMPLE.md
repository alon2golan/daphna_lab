# ESC-50 / SSAST: feature extraction, AL sweep and comparisons

Full command sequence for the cluster. Paths follow
`audio_embeddings/configs/esc50/ssast_al_hps_sweep.yaml` (which inherits
`ssast_all_methods_sweep.yaml`). The checkpoint and its provenance JSON live in
`models_src/SSAST/pretrained_model/`. Run from the repo root.

```bash
cd /cs/labs/daphna/yael.bs444/projects/daphna_lab
source .venv-audio/bin/activate

P=/cs/labs/daphna/yael.bs444/projects/daphna_lab/audio_embeddings
ESC=$P/data/datasets/ESC-50
FSD=$P/data/datasets/FSD50K
SL=/cs/labs/daphna/yael.bs444/slurm
CKPT=$P/models_src/SSAST/pretrained_model/SSAST-Base-Frame-400.pth
PROV=$P/models_src/SSAST/pretrained_model/ssast_pretrained.provenance.json
CFG=audio_embeddings/configs/esc50/ssast_al_hps_sweep.yaml
```

## A. Linear-probe sweep (29 jobs)

```bash
# 1. Manifest (skip if $ESC/esc50.jsonl already exists)
python -m audio_embeddings manifest --dataset esc50 --root $ESC --output $ESC/esc50.jsonl

# 2. Pack audio. This writes $ESC/audio_index.json, the path the config's audio_index expects.
#    Skip if that file already exists (for example from the BEATs runs).
python -m audio_embeddings pack-audio --manifest $ESC/esc50.jsonl --output $ESC --batch-size 500

# 3. SSAST extraction array (one task per archive).
#    --preprocessing-config makes the cache's preprocessing_id match the run's (10.24 s window).
python -m audio_embeddings extract-array \
  --preprocessing-config $CFG \
  --manifest $ESC/esc50.jsonl \
  --audio-index $ESC/audio_index.json \
  --model ssast \
  --checkpoint $CKPT \
  --checkpoint-metadata $PROV \
  --output $P/features/esc50-ssast \
  --job-dir $SL/esc50-ssast-extract \
  --batch-size 32 --device cuda --gres gg:g0 \
  --temporary-root /tmp/yael.bs444/audio-extract \
  --activate /cs/labs/daphna/yael.bs444/projects/daphna_lab/.venv-audio/bin/activate \
  --working-directory /cs/labs/daphna/yael.bs444/projects/daphna_lab

EXTRACT_JOB=$(sbatch --parsable $SL/esc50-ssast-extract/audio-extract-array.sh)

# 4. Finalize. This writes $P/features/esc50-ssast/feature_cache, the path the config's feature_cache expects.
cat > $SL/finalize-esc50-ssast.sh <<'EOF'
#!/bin/bash
set -euo pipefail
cd /cs/labs/daphna/yael.bs444/projects/daphna_lab
source .venv-audio/bin/activate
P=/cs/labs/daphna/yael.bs444/projects/daphna_lab/audio_embeddings
python -m audio_embeddings finalize-extract \
  --manifest $P/data/datasets/ESC-50/esc50.jsonl \
  --audio-index $P/data/datasets/ESC-50/audio_index.json \
  --output $P/features/esc50-ssast
EOF
FINALIZE_JOB=$(sbatch --parsable --dependency="afterok:${EXTRACT_JOB}" $SL/finalize-esc50-ssast.sh)

# 5. AL sweep array, started only after finalize succeeds (run once without --submit to inspect)
python -m audio_embeddings sweep --config $CFG \
  --job-dir $SL/esc50-ssast-al-hps \
  --dependency "afterok:${FINALIZE_JOB}" --submit
```

The 29 jobs are:
- **Linear probe:** random, uncertainty, min_margin and max_entropy (each with warm start
  1, 5 or 10), core_set and typiclust (`l2` and `identity` features), probcover (delta 0.10,
  0.25 or 0.50) and max_herding (sigma 0.10, 0.25 or 0.50).
- **Two methods are not linear probe:**
  - BALD (9 jobs: warm start x MC passes) runs as `frozen_representation`, an MLP head with
    dropout 0.2. A linear probe has dropout 0, so its MC-dropout passes would all be identical.
  - CLS-AL only works in `fine_tune` mode, so it is in variant B.

## B. Fine-tuning on ESC-50 (10 jobs, one per method including CLS-AL)

This needs the archives from step 2 and the cache from step 4. Each job re-encodes the pool
from audio every round.

```bash
python -m audio_embeddings sweep \
  --config audio_embeddings/configs/esc50/ssast_finetune_sweep.yaml \
  --job-dir $SL/esc50-ssast-finetune --submit
```

The fine-tune settings are: encoder learning rate `1e-5`, batch size 16 and a linear head
(BALD uses the `[512]` head with dropout 0.2). Each job runs 5 folds x 5 seeds x 10 budgets of
full SSAST training (1024-frame input), so it can exceed the 72 h limit. The runs are
resumable: if a task times out, resubmit that index with
`sbatch --array=<idx> $SL/esc50-ssast-finetune/<array script>.sh`. Don't edit the config
between submissions, because a config change makes the resume state incompatible.

## C. FSD50K source fine-tuning (no ESC-50 overlap), then the linear-probe sweep

`configs/finetune/ssast_fsd50k_source.yaml` trains on FSD50K train+val and drops every row that
shares a Freesound ID or audio hash with ESC-50 or UrbanSound8K. SSAST is saved in its
pretraining layout, so the source config keeps the default 10.24 s / 1024-frame frontend.

```bash
# C1. FSD50K data (skip steps that are already done, for example from the BEATs runs)
python -I audio_embeddings/data/datasets/FSD50K/prepare.py --delete-archives
python -m audio_embeddings manifest --dataset fsd50k --root $FSD --output $FSD/fsd50k.jsonl
#     The SSAST source config reads FSD50K through archives ($FSD/audio_index.json):
python -m audio_embeddings pack-audio --manifest $FSD/fsd50k.jsonl --output $FSD --batch-size 500

# C2. Fine-tune SSAST on FSD50K (the archives expand to ~23 GB under temporary_audio_root)
cat > $SL/finetune-ssast-fsd50k.sh <<'EOF'
#!/bin/bash
#SBATCH --time=72:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --gres=gg:g0
#SBATCH --output=/cs/labs/daphna/yael.bs444/slurm/finetune-ssast-fsd50k-%j.out
set -euo pipefail
cd /cs/labs/daphna/yael.bs444/projects/daphna_lab
source .venv-audio/bin/activate
python -m audio_embeddings finetune-source \
  --config audio_embeddings/configs/finetune/ssast_fsd50k_source.yaml --device cuda
EOF
sbatch $SL/finetune-ssast-fsd50k.sh
# There is no mid-run resume: a crashed run restarts from the base checkpoint.

# C3. After it finishes: check the excluded overlap, then point a stable symlink at the hashed output dir
CK=/cs/labs/daphna/yael.bs444/checkpoints/ssast-finetune-source
FT_DIR=$(ls -dt $CK/ssast-ft-fsd50k-*/ | head -1)
grep -A3 excluded_overlap $FT_DIR/provenance.json
ln -sfn ${FT_DIR%/} $CK/ssast-ft-fsd50k

# C4. Extract ESC-50 features with the fine-tuned checkpoint (the extract guard re-checks the overlap)
python -m audio_embeddings extract-array \
  --preprocessing-config audio_embeddings/configs/esc50/ssast_ftfsd50k_al_sweep.yaml \
  --manifest $ESC/esc50.jsonl \
  --audio-index $ESC/audio_index.json \
  --model ssast \
  --checkpoint $CK/ssast-ft-fsd50k/ssast_finetuned.pth \
  --checkpoint-metadata $CK/ssast-ft-fsd50k/provenance.json \
  --output $P/features/esc50-ssast-ftfsd50k \
  --job-dir $SL/esc50-ssast-ftfsd50k-extract \
  --batch-size 32 --device cuda --gres gg:g0 \
  --temporary-root /tmp/yael.bs444/audio-extract \
  --activate /cs/labs/daphna/yael.bs444/projects/daphna_lab/.venv-audio/bin/activate \
  --working-directory /cs/labs/daphna/yael.bs444/projects/daphna_lab

EXTRACT_JOB=$(sbatch --parsable $SL/esc50-ssast-ftfsd50k-extract/audio-extract-array.sh)

cat > $SL/finalize-esc50-ssast-ftfsd50k.sh <<'EOF'
#!/bin/bash
set -euo pipefail
cd /cs/labs/daphna/yael.bs444/projects/daphna_lab
source .venv-audio/bin/activate
P=/cs/labs/daphna/yael.bs444/projects/daphna_lab/audio_embeddings
python -m audio_embeddings finalize-extract \
  --manifest $P/data/datasets/ESC-50/esc50.jsonl \
  --audio-index $P/data/datasets/ESC-50/audio_index.json \
  --output $P/features/esc50-ssast-ftfsd50k
EOF
FINALIZE_JOB=$(sbatch --parsable --dependency="afterok:${EXTRACT_JOB}" \
  $SL/finalize-esc50-ssast-ftfsd50k.sh)

# C5. Same 29-job AL sweep as variant A, on the FSD50K-tuned features
python -m audio_embeddings sweep \
  --config audio_embeddings/configs/esc50/ssast_ftfsd50k_al_sweep.yaml \
  --job-dir $SL/esc50-ssast-ftfsd50k-al-hps \
  --dependency "afterok:${FINALIZE_JOB}" --submit
```

## Comparison graphs

| Variant | Config | Output |
|---|---|---|
| A. Linear probe | `configs/esc50/ssast_al_hps_sweep.yaml` | `outputs/esc50-ssast-al-hps` |
| B. Full fine-tuning on ESC-50 | `configs/esc50/ssast_finetune_sweep.yaml` | `outputs/esc50-ssast-finetune` |
| C. FSD50K-tuned SSAST, then linear probe | `configs/finetune/ssast_fsd50k_source.yaml` + `configs/esc50/ssast_ftfsd50k_al_sweep.yaml` | `outputs/esc50-ssast-ftfsd50k` |

```bash
O=/cs/labs/daphna/yael.bs444/outputs
python -m audio_embeddings summarize --base-dir $O/esc50-ssast-al-hps
python -m audio_embeddings summarize --base-dir $O/esc50-ssast-finetune
python -m audio_embeddings summarize --base-dir $O/esc50-ssast-ftfsd50k

# One figure per (dataset, backbone, metric) over every ESC-50 run; SSAST and BEATs get separate figures
python -m audio_embeddings summarize --base-dir $O --recursive --label-setting single \
  --output $O/summaries/esc50-lp-vs-ft-vs-fsd50k --metric accuracy macro_f1
```

In the combined summary, lines are labeled `method / adaptation`, and FSD50K-tuned runs as
`method / ssast+ft:fsd50k / linearprob`. Add `--include-incomplete` to see B before all of its
runs have finished.

## Before submitting

- `ssast_pretrained.provenance.json` must contain `evaluation_audio_excluded: true`.
- The SSAST source config excludes UrbanSound8K as well as ESC-50, so
  `data/datasets/UrbanSound8K/urbansound8k.jsonl` must exist before C2. If you don't have it,
  remove that line from `exclude_targets`.
- None of these configs has a `validation:` block, so `select-hps` won't work on these runs
  because it needs `val_*` columns. `summarize` works.
