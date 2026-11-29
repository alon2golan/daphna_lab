#!/bin/bash
set -euo pipefail
projects=/cs/labs/daphna/tomn/projects
root=$projects/cifar100n_expansion_20261129/herding
python=$projects/daphna_lab/.venv-vast/bin/python
cd "$root"
declare -A ids
for item in balanced:cifar100_balanced_compare_20261120:19 fixed:cifar100_balanced_depths_20261123:19 reference:cifar100_herding_20261119:2 js:cifar100_js_followup_20261120:9 extension:cifar100_js_broadcast_depths_20261129:2; do
 IFS=: read -r family archive last <<< "$item"
 if [[ -f "$root/jobs.txt" ]] && prior=$(awk -v f="$family" '$1==f {print $2}' "$root/jobs.txt") && [[ -n "$prior" ]]; then
  ids[$family]=$prior
  continue
 fi
 "$python" run.py "$family"
 dep=()
 case "$family" in
 fixed) dep=(--dependency="aftercorr:${ids[balanced]}");;
 js|extension) dep=(--dependency="afterok:${ids[reference]}_2");;
 esac
 script="$root/$family/worker.sh"
 sed '/^#SBATCH/d; /-u -m deep_al/d' "$projects/$archive/study/bulk.sh" > "$script"
 printf 'export MPLCONFIGDIR=%q\n' "$root/$family/matplotlib_cache" >> "$script"
 printf '%q -u %q %q "$SLURM_ARRAY_TASK_ID"\n' "$python" "$root/run.py" "$family" >> "$script"
 ids[$family]=$(sbatch --parsable --job-name="100n-$family" --partition=short --gres=gg:g0:1,vmem:8g --cpus-per-task=8 --mem=24G --time=2-00:00:00 --array="0-$last%8" --output="$root/$family/%A_%a.log" "${dep[@]}" "$script")
 echo "$family ${ids[$family]}" | tee -a "$root/jobs.txt"
done
