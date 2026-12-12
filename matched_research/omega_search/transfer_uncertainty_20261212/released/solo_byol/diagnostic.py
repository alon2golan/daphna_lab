"""Evaluate the two-action hypothesis on withheld labels of eligible training neighbors after selection."""
import csv,hashlib,json
from pathlib import Path
import numpy as np

from geometry import CACHE,DATA,ROOT


def membership(rows,y):
    h=hashlib.sha256()
    for v in (rows,y):
        v=np.ascontiguousarray(v,dtype=np.int64);h.update(str(v.shape).encode());h.update(v.tobytes())
    return h.hexdigest()


def main():
    near=np.load(CACHE/'neighbors.npy');cold=np.load(CACHE/'cold.npy');rows=np.load(DATA/'eligible_rows.npy');truth=np.load(DATA/'train_targets.npy')[rows]
    pool=np.ones(len(rows),bool);pool[cold]=False
    result=[]
    for path in sorted(DATA.glob('observed_*.npy')):
        _,case,draw=path.stem.split('_');obs=np.load(path)[rows];saved=CACHE/'probabilities'/(membership(rows[cold],obs[cold])+'.npz')
        if not saved.exists():continue
        with np.load(saved) as f:p=f['p']
        mode=p.argmax(1);error=1-p.max(1);contributions=[];takes=[];corr=[];observed=[];actual=[];cleanpair=[]
        for lo in range(0,len(p),512):
            ids=np.arange(lo,min(lo+512,len(p)));nbr=near[ids];d=.5*np.abs(p[nbr]-p[ids,None]).sum(2);v=np.maximum(error[nbr]-d,0)
            choose=v>0;valid=pool[ids,None]&pool[nbr];base=(mode[nbr]==truth[nbr]);obs_correct=(obs[ids,None]==truth[nbr]);clean_same=(truth[ids,None]==truth[nbr])
            for target,val in [(contributions,v),(takes,choose),(corr,base),(observed,obs_correct),(actual,np.where(choose,obs_correct,base)),(cleanpair,clean_same)]:target.append(np.where(valid,val,np.nan))
        pred,take,base,copy,decision,purity=(np.concatenate(v) for v in [contributions,takes,corr,observed,actual,cleanpair]);eligible=np.flatnonzero(pool & np.isfinite(pred).any(1));w=np.nanmean(pred[eligible],axis=1)
        ranking=eligible[np.lexsort((eligible,w))];q=len(ranking)//5
        for name,js in [('all',eligible),('top_20_percent',ranking[-q:]),('bottom_20_percent',ranking[:q])]:
            valid=np.isfinite(pred[js]);usable=take[js][valid].astype(bool);use=copy[js][valid];baseline=base[js][valid]
            result.append(dict(condition=case,draw=int(draw),budget=100,targets=len(js),eligible_pairs=int(valid.sum()),group=name,
                share_copy=usable.mean(),predicted_gain_pp=100*np.nanmean(pred[js]),measured_two_action_gain_pp=100*(np.nanmean(decision[js])-np.nanmean(base[js])),
                copy_accuracy_when_used=100*use[usable].mean() if usable.any() else None,current_accuracy_when_used=100*baseline[usable].mean() if usable.any() else None,
                latent_neighbor_agreement=100*np.nanmean(purity[js]),observed_copy_always=100*np.nanmean(copy[js])))
    if result:
        with (ROOT/'training_pair_diagnostic.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(result[0]));w.writeheader();w.writerows(result)
        print('completed training-pair diagnostics',len(result)//3,flush=True)

if __name__=='__main__':main()
