#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
exec 9>submit.lock
flock -x 9
opt=(--parsable -p short --kill-on-invalid-dep=yes --exclude='ampere-01,gringolet-02,creek-[01-02],dumfries-[004-010],binky-[01-05]')
[[ -s order.id ]] || sbatch "${opt[@]}" -c 6 --mem=38G -t 04:00:00 -J consensus1nn-order -o 'order-%j.log' --wrap='bash job.sh choose_byol' >order.id
[[ -s score.id ]] || sbatch "${opt[@]}" --dependency="afterok:$(cat order.id)" -c 4 --mem=12G -t 01:15:00 -J consensus1nn-score -o 'score-%j.log' --wrap='bash job.sh readout' >score.id
paste order.id score.id
