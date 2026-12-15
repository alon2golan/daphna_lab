#!/bin/bash
set -euo pipefail
p=/cs/labs/daphna/tomn/projects
orig="$p/neighbour_10000_20261215"
export SLURM_CONF=/vol/slurm/phoenix/slurm.conf PATH=/vol/slurm/phoenix/bindir/bin:$PATH
if [[ ! -s schedule.json ]];then
   PYTHONPATH="$orig" "$p/daphna_lab/.venv-vast/bin/python" batch.py plan
fi
while read -r key array;do
   if [[ "$key" == grid ]];then
       bash launch.sh grid batch "$array%144" 1 6G grid
   else
       dep=$(cat "$orig/logs/$key.id")
       AFTER="$dep" bash launch.sh "after$key" batch "$array%8" 1 6G "$key"
   fi
done < <(python3 -c 'import json; p=json.load(open("schedule.json")); print("grid","0-"+str(len(p["jobs"])-1)); [print(stage,",".join(ids)) for stage,ids in p["deps"].items()]')
