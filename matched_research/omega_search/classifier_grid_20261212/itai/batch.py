"""Run a deterministic shard of the frozen grid. Pending adaptive histories have their own dependencies."""
import json,sys,os
from collections import defaultdict
from pathlib import Path
from cells import BANKS,BUDGETS,ORDER,CASES,arms,valid,name,warm
from common import history,get,TASKS,ROOT

HERE=Path(__file__).resolve().parent
def build():
    jobs=[]
    waits=defaultdict(list)
    for b in BANKS:
        fixed=[]
        for n in [200,300,400,100,500,1000,2000,*[v for v in ORDER if v not in (100,200,300,400,500,1000,2000)]]:
            for c in CASES:
                for m in arms(b,c):
                    cell=(b,c,m,n)
                    if not valid(*cell) or cell in warm():continue
                    if m in ('uherding','npc') and n>2000:
                        it=TASKS.index((b,c))
                        if m=='npc':
                            ready=history(b,f'npc_{c}_{n}').is_file()
                            before='resume' if it<3 else 'npc'
                        else:
                            it+=3
                            before='margin' if b=='imagenet50' else 'marginC'
                            path='uherding_'+c
                            ready=history(b,path).is_file() and len(get(b,path))>=n
                        if not ready:
                            waits[before,str(it)].append(cell)
                            continue
                    fixed.append(cell)
        # Alternate acquisition types and noise levels across tasks.
        step=6 if b=='imagenet50' else 9
        for j in range(0,len(fixed),step):
            jobs.append(fixed[j:j+step])
    jobs.sort(key=lambda rows:(0 if rows[0][1]=='clean' else 1,ORDER.index(rows[0][3]),rows[0][0]))
    deps=defaultdict(dict)
    for (stage,i),cells in waits.items():deps[stage][i]=cells
    all_cells=warm()+sum(jobs,[])+sum(waits.values(),[])
    assert len(set(all_cells))==len(all_cells)==4227
    for stage,indices in deps.items():
        assert all(len(group)<=16 for group in indices.values())
    with (HERE/'schedule.json').open('x') as f:json.dump(dict(jobs=jobs,deps=deps),f)
    print('ready',len(jobs),sum(map(len,jobs)),'delayed',sum(map(len,waits.values())))
    for k,v in deps.items():print(k,len(v))

def execute(index,stage):
    from run_cells import Study,output
    plan=json.loads((HERE/'schedule.json').read_text())
    batch=plan['jobs'][index] if stage=='grid' else plan['deps'][stage][str(index)]
    if all(output(t).exists() for t in batch):return
    study=Study(batch[0][0])
    for cell in batch:
        b,c,m,n=cell
        if output(cell).exists():continue
        if m=='npc' and (ROOT/'private'/b/c/'empty.json').exists():
            end=json.loads((ROOT/'private'/b/c/'empty.json').read_text())['budget']
            if n>=end:
                print('Undefined NPC subset',name(cell),end)
                continue
        study.attempt(tuple(cell))
        if not output(cell).exists():
            raise RuntimeError('Missing input or outstanding task '+name(cell))
if __name__=='__main__':
    if sys.argv[1]=='plan':build()
    else:execute(int(sys.argv[1]),sys.argv[2])
