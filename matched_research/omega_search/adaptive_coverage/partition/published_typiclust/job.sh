#!/bin/bash
#SBATCH --partition=short
#SBATCH --mem=20G
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
study=$p/cifar100_partition_weights_20261203
src=$p/cifar100_herding_20261119/source
official=$p/cifar_matched_npc_20261127
deep_al=$official/active_learning_with_label_noise-733651bb0943a96392895103eb2ffc4e99a7c7d1/deep-al
export PYTHONPATH="$study:$p/cifar100_probcover_heads_20261202:$p/cifar100_broadcast_margin_20261129/sparse:$src:$deep_al:$official/source:$official/runtime_deps:$p/vast_followup_20261024/runtime_deps:$p/vast_expanded_20261019/runtime_deps"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
cd "$src"
exec "$p/daphna_lab/.venv-vast/bin/python" -u "$study/published_typiclust/run_typiclust.py" "$@" ${SLURM_ARRAY_TASK_ID:+"$SLURM_ARRAY_TASK_ID"}
