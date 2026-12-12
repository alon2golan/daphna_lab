"""Resubmit only unfinished cells whose submitted job and dependent fits have all ended."""
import os
from pathlib import Path
import subprocess

from mass_projection import ARMS,CASES

ROOT=Path(__file__).resolve().parent
os.environ['SLURM_CONF']='/vol/slurm/phoenix/slurm.conf'
os.environ['PATH']='/vol/slurm/phoenix/bindir/bin:'+os.environ['PATH']


def states(job):
    output=subprocess.check_output(['sacct','-X','-n','-P','-j',job,'-o','jobid%50,state%40'],text=True)
    out={}
    for line in output.splitlines():
        ident,state,*_=line.split('|')
        if ident.startswith(job+'_') and ident.removeprefix(job+'_').isdigit():
            out[int(ident.removeprefix(job+'_'))]=state.split()[0]
    return out


def run():
    dead={'COMPLETED','FAILED','CANCELLED','TIMEOUT','NODE_FAIL','OUT_OF_MEMORY','DEPENDENCY'}
    for bank in ['simclr','imagenet50','byol']:
        cases=CASES[:-1] if bank=='imagenet50' else CASES
        jobs={}
        for stage in ['acquire','fit']:
            f=ROOT/'logs'/(bank+'-'+stage+'.id')
            if not f.is_file():break
            jobs[f.read_text().strip()]=set(range(len(cases)))
        if len(jobs)<2:continue
        for f in [*(ROOT/'logs').glob('repair-'+bank+'-*.id'),*(ROOT/'logs').glob('reconcile-'+bank+'-*.id')]:
            mask=f.with_suffix('.indices')
            if not mask.exists():continue
            jobs[f.read_text().strip()]=set(map(int,mask.read_text().strip().split(',')))
        lookup={job:states(job) for job in jobs}
        ready=[]
        for i,case in enumerate(cases):
            dest=ROOT/bank/'native'
            if all((dest/f'{case}_{m}.csv').exists() and len((dest/f'{case}_{m}.csv').read_text().splitlines())==15 for m in ['uherding_replay',*ARMS]):continue
            relevant=[lookup[job].get(i) for job,ids in jobs.items() if i in ids]
            if relevant and all(s in dead for s in relevant):
                if len(relevant)>=4:
                    print('Worker requires log inspection',bank,case,relevant,flush=True)
                else:ready.append(i)
        if not ready:continue
        indexes=','.join(map(str,ready))
        count=len(list((ROOT/'logs').glob('reconcile-'+bank+'-*.id')))
        receipt=ROOT/'logs'/f'reconcile-{bank}-{count+1}.id'
        cmd=['sbatch','--parsable','-p','short','--gres=gg:g0:1,vmem:8g','-c','3','--mem=24G','-t','08:00:00',
             '--array='+indexes+'%4','--exclude=creek-[01-04],dumfries-[004-010],binky-[01-05],gringolet-[02-03],wadi-04,incitatus-02',
             '-J','mass-resume-'+bank,'-o',str(ROOT/'logs'/(bank+'-resume-%A_%a.log')),
             '--wrap',f'bash job.sh acquire {bank} $SLURM_ARRAY_TASK_ID && bash job.sh fit {bank} $SLURM_ARRAY_TASK_ID']
        job=subprocess.check_output(cmd,text=True,cwd=ROOT).strip()
        receipt.with_suffix('.indices').write_text(indexes+'\n');receipt.write_text(job+'\n')
        print(bank,indexes,job,flush=True)


if __name__=='__main__':
    import fcntl
    with (ROOT/'logs/reconcile.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        run()
