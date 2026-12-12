"""Decompose existing noisy source weights without changing the graph or its iteration."""
import csv,json,os,sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from study import ROOT,FOUR,BUDGETS,frozen,membership,save_csv
from model import cell_masses,source


def run(bank,arm):
    parent=ROOT/bank/arm;mixfile=parent/'mixing.json'
    if not mixfile.exists():return
    mix=json.loads(mixfile.read_text());times={(v['budget'],v['condition']):v['steps'] for v in mix['finished']}
    if not times:return
    path=parent/'accuracy.csv'
    if not path.exists():return
    records=[r for r in csv.DictReader(path.open()) if r.get('release_protocol')=='historical_centered_start']
    if not records:return
    dest=ROOT/'class_balance'/bank/arm;dest.mkdir(parents=True,exist_ok=True);out=dest/'accuracy.csv';data=list(csv.DictReader(out.open())) if out.exists() else [];done={(int(r['budget']),r['condition']) for r in data}
    if all((int(r['budget']),r['condition']) in done for r in records):return
    raw,_,truth,rows,order,labels=frozen(bank,arm);local=bank in ('fresh','stl21','stl22');device='cpu' if local else 'cuda';torch.set_num_threads(3);torch.backends.cuda.matmul.allow_tf32=False
    z=F.normalize(torch.tensor(np.asarray(raw),dtype=torch.float32,device=device),dim=1);mass=cell_masses(z,order,BUDGETS)
    base=Path(os.environ.get('POISSON_CACHE','/private/tmp/poisson-source-mass-20261212' if local else str(ROOT/'cache')))/bank/arm
    for row in records:
        b=int(row['budget']);case=row['condition'];t=times[b,case]
        if (b,case) in done:continue
        ids=order[:b];_,pin,y=labels[case];obs=y[ids];assert pin==row['annotation_sha256'] and membership(rows[ids],obs)==row['membership_key']
        g=np.concatenate([np.load(base/f'block{start:04d}_T{t}.npy') for start in range(0,b,100)],axis=1)
        _,inv,counts=np.unique(obs,return_inverse=True,return_counts=True);v=mass[b];mean=np.bincount(inv,weights=v)/counts
        assert mean.min()>0;within=v/mean[inv];only=mean[inv]
        np.testing.assert_allclose(np.bincount(inv,weights=within),counts,atol=1e-10);np.testing.assert_allclose(v,within*only,atol=1e-12)
        result={k:row[k] for k in ['bank','selector','condition','draw','seed','budget','annotation_sha256','membership_key','test_count']}
        for name,w in [('unit',np.ones(b)),('mass',v),('within',within),('class_only',only)]:
            cls,rhs,scale=source(obs,w);f=(g@rhs)*scale;pred=cls[f.argmax(1)];acc=100*np.mean(pred==truth)
            if name in ('unit','mass'):
                np.testing.assert_allclose(acc,float(row[name]),atol=1e-10,rtol=0)
                if b in FOUR:np.testing.assert_array_equal(pred,np.load(parent/f'{case}_{b}_{name}.npy'))
            result[name]=acc
        data.append(result);done.add((b,case));save_csv(out,data)
    print(bank,arm,len(data),'replayed and decomposed',flush=True)


if __name__=='__main__':run(*sys.argv[1:3])
