"""Restart only our two demonstrably stalled tasks, preserving all completed experiment outputs."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

ROOT=Path(__file__).resolve().parent
os.environ['PATH']='/vol/slurm/phoenix/bindir/bin:'+os.environ['PATH']
os.environ['SLURM_CONF']='/vol/slurm/phoenix/slurm.conf'
plan=((1,'sym20'),(5,'asym20'))
src='32913992';dest=ROOT/'logs/resource-restart';dest.mkdir(exist_ok=True)
receipt=dest/'job.json'
if receipt.exists():
    print(receipt.read_text());raise SystemExit
indices=[];scientific={}
for i,c in plan:
    token=src+'_'+str(i)
    job=subprocess.check_output(['squeue','-h','-j',token,'-o','%j|%t|%N'],text=True).strip()
    final=ROOT/'simclr/evaluation/orders'/c/'ratio_margin.npz'
    if final.exists() or not job:continue
    if not job.startswith('mass-repair-simclr|R|'):raise RuntimeError(job)
    path=ROOT/'simclr/rounds'/c
    records=list(path.glob('*/*.json'))
    age=time.time()-max(f.stat().st_mtime for f in records)
    if age<2400:continue
    shutil.copytree(path,dest/c,dirs_exist_ok=True)
    log=ROOT/'logs'/f'repair-simclr-{token}.log'
    shutil.copy2(log,dest/log.name)
    indices.append(i);scientific[c]={'json_rounds_preserved':len(records),'checkpoint_idle_seconds':round(age),'prior':job}
if not indices:print('No stalled index meets the fixed conditions');raise SystemExit
sel=','.join(map(str,indices))
command=['sbatch','--hold','--parsable','-p','short','--gres=gg:g0:1,vmem:8g','-c','12','--mem=32G','-t','04:00:00',
    '--array='+sel+'%2','--exclude=ampere-01,arion-02,creek-[01-04],dumfries-[004-010],binky-[01-05],gringolet-[02-03],wadi-04,incitatus-02',
    '-J','mass-cpu12-simclr','-o',str(ROOT/'logs'/'simclr-cpu12-%A_%a.log'),'--wrap',
    'bash job.sh acquire simclr $SLURM_ARRAY_TASK_ID && bash job.sh fit simclr $SLURM_ARRAY_TASK_ID']
new=subprocess.check_output(command,text=True,cwd=ROOT).strip()
assert new.isdigit()
record=dict(original=src,replacement=new,indices=indices,checkpoints=scientific,unchanged_classifier_and_rng=True)
receipt.write_text(json.dumps(record,indent=2)+'\n')
# A held, confirmed replacement and a full checkpoint snapshot exist before stopping the hung workers.
try:subprocess.run(['scancel',*[src+'_'+str(i) for i in indices]],check=True)
finally:subprocess.run(['scontrol','release',new],check=True)
print(json.dumps(record),flush=True)
