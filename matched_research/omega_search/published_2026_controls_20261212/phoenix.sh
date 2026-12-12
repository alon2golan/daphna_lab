#!/usr/bin/env bash
set -euo pipefail
original=/cs/labs/daphna/tomn/projects
study=$original/published_2026_controls_20261212
source_dir=$original/cifar100_herding_20261119/source
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$study/mpl"
export PYTHONPATH="$original/prototype_paper_controls_20261211:$original/prototype_transfer_20261211:$original/covherding_consensus_target_20261211:$original/covherding_balanced_coverage_20261211:$original/covherding_uncertainty_curve_20261211:$original/imagenet50_covsplit_20261208:$original/cifar100_covsplit_20261208:$original/cifar100_uncertain_uncovered_20261203:$source_dir:$original/cifar_matched_npc_20261127/active_learning_with_label_noise-733651bb0943a96392895103eb2ffc4e99a7c7d1/deep-al:$original/cifar_matched_npc_20261127/source:$original/cifar_matched_npc_20261127/runtime_deps:$original/vast_followup_20261024/runtime_deps:$original/vast_expanded_20261019/runtime_deps"
cd "$source_dir"
if [[ "$1" == cpu-check ]]; then
  exec 8>"$study/$2/cpu-check-$3.lock"
  flock -x 8
  exec "$original/daphna_lab/.venv-vast/bin/python" -u "$study/native_cpu_check.py" "$2" "$3"
fi
if [[ "$1" == prototypes ]]; then
  exec 8>"$study/$2/prototypes.lock"
  flock -x 8
  exec "$original/daphna_lab/.venv-vast/bin/python" -u "$study/paired_prototypes.py" "$2"
fi
if [[ "$1" != verify ]]; then
  exec 8>"$study/$2/$1_$3.lock"
  flock -x 8
fi
exec "$original/daphna_lab/.venv-vast/bin/python" -u "$study/original_bank.py" "$@"
