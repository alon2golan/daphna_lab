"""Resume only physically incomplete classifier jobs whose previous instances exited."""
import csv
import fcntl
import os
from pathlib import Path
import subprocess
from assignment import ARMS, CASES

ROOT=Path(__file__).resolve().parent
os.environ['SLURM_CONF']='/vol/slurm/phoenix/slurm.conf'
os.environ['PATH']='/vol/slurm/phoenix/bindir/bin:'+os.environ['PATH']


def states(job):
    txt=subprocess.check_output(['sacct','-X','-n','-P','-j',job,'-o','jobid%50,state%40'],text=True)
    return {int(name.split('_')[1]):state.split()[0] for row in txt.splitlines() if row
            for name,state,*_ in [row.split('|')] if name.startswith(job+'_') and name.split('_')[1].isdigit()}


def run():
    for bank in ['simclr','imagenet50','byol']:
        cases=CASES[:-1] if bank=='imagenet50' else CASES
        items=[(case,a) for case in cases for a in ARMS]
        original=(ROOT/'logs'/f'{bank}-fit.id').read_text().strip()
        statuses={original:states(original)}
        attempts={}
        for f in (ROOT/'logs').glob('resume-'+bank+'*.id'):
            job=f.read_text().strip();statuses[job]=states(job)
            for i in map(int,f.with_suffix('.indices').read_text().split(',')):attempts.setdefault(i,[]).append(job)
        failed={'COMPLETED','FAILED','CANCELLED','TIMEOUT','NODE_FAIL','OUT_OF_MEMORY','DEPENDENCY'}
        missing=[]
        for i,(case,arm) in enumerate(items):
            order=ROOT/bank/'nearest'/f'{case}_{arm}.csv'
            dest=ROOT/bank/'native'/f'{case}_{arm}.csv'
            if not order.exists() or (dest.is_file() and len(list(csv.DictReader(dest.open())))==(14 if case=='clean' else 4)):continue
            prior=[original,*attempts.get(i,[])]
            if len(prior)>2:continue
            if all(statuses[j].get(i) in failed for j in prior):missing.append(i)
        if missing:
            ids=','.join(map(str,missing))
            path=ROOT/'logs'/f'resume-{bank}-{len(list((ROOT/"logs").glob("resume-"+bank+"*.id")))+1}.id'
            command=['sbatch','--parsable','-p','short','--gres=gg:g0:1,vmem:8g','-c','3','--mem=20G','-t','04:00:00','--array='+ids+'%5',
                '--exclude=creek-[01-04],dumfries-[004-010],binky-[01-05],gringolet-[02-03],wadi-04,incitatus-02',
                '-J','vote-resume-'+bank,'-o',str(ROOT/'logs'/(bank+'-resume-%A_%a.log')),
                '--wrap',f'bash job.sh fit {bank} $SLURM_ARRAY_TASK_ID']
            job=subprocess.check_output(command,text=True,cwd=ROOT).strip()
            path.with_suffix('.indices').write_text(ids+'\n');path.write_text(job+'\n')
            print(bank,'resumed',ids,job,flush=True)


if __name__=='__main__':
    with (ROOT/'logs/resume.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX);run()
