#!/bin/bash
#SBATCH --partition=short
#SBATCH --gres=gg:g0:1,vmem:8g
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --job-name=risk-native
set -euo pipefail
projects=/cs/labs/daphna/tomn/projects
work=$projects/cifar100_risk_native_20261129
mode=risk
if [[ "${1:-}" == split ]]; then
    shift
    work=$projects/cifar100_split_native_20261129
    mode=split
fi
source_dir=$projects/cifar100_herding_20261119/source
threads="${SLURM_CPUS_PER_TASK:-2}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads"
export PYTHONPATH="$source_dir:$projects/vast_followup_20261024/runtime_deps:$projects/vast_expanded_20261019/runtime_deps"
export MPLCONFIGDIR="$work/matplotlib_cache"
cd "$source_dir"
exec "$projects/daphna_lab/.venv-vast/bin/python" -u "$work/run.py" --study "$mode" "$@"
