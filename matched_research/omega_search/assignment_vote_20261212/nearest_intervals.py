"""Condition on trained trajectories, pair test images across every budget and annotation draw."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
from assignment import ARMS,BUDGETS,CASES,PARENTS

ROOT=Path(__file__).resolve().parent
P=ROOT.parent
CORE=('maxherding','uherding','probcover')


def confidence(outcome,y):
    # Stratified estimate under independent test-image sampling within each clean class.
    mean=float(outcome.mean());variance=0.
    for c in np.unique(y):
        values=outcome[y==c]
        variance+=(len(values)/len(y))**2*float(np.var(values,ddof=1))/len(values)
    error=1.959963984540054*np.sqrt(variance)
    return 100*mean,100*(mean-error),100*(mean+error)


def run(bank):
    from exploratory_nn import neighbors
    sys.path.insert(0,str(P/'prototype_maxherding_20261211'))
    from maxhead import read_order,t
    t.CASES=CASES;_,src,view,eligible,annot,observed,truth=t.archive(bank)
    train=np.load(view/'train_features.npy',mmap_mode='r');test=np.load(view/'test_features.npy',mmap_mode='r')
    folder=ROOT/bank;cases=CASES[:-1] if bank=='imagenet50' else CASES
    accum={};keys={};checks=0
    for case in cases:
        correct={}
        for m in (*CORE,*ARMS):
            if m=='uherding' and bank=='byol' and case=='asym40':
                # The original December fill used the same tree for both 40% vectors.
                rows=np.load(P/'cifar100_grid_fill_20261201/trajectories/asym40_uherding/inputs_1400/partitions/labeled_indices.npy')
                inv=np.full(50000,-1,int);inv[eligible]=np.arange(len(eligible));ids=inv[rows]
                np.testing.assert_array_equal(rows,eligible[ids])
                assert len(ids)==len(np.unique(ids))==1400 and ids.min()>=0
            elif m in CORE:
                ids=read_order(bank,src,case if m=='uherding' else 'clean',m,eligible)
            else:
                with np.load(folder/'evaluation/orders'/case/(m+'.npz')) as z:ids=z['local']
            handle=ids.tobytes()
            if handle in keys:nn=keys[handle]
            else:
                nn=neighbors(train,test,ids)
                if m in ['maxherding','probcover']:keys[handle]=nn
            correct[m]=observed[case][nn]==truth
            if m in ARMS:
                rows=list(csv.DictReader((folder/'nearest'/f'{case}_{m}.csv').open()))
                actual=np.array([float(v['one_nn']) for v in rows])
                np.testing.assert_allclose(actual,100*correct[m].mean(1),rtol=0,atol=1e-7);checks+=14
        external=np.stack([correct[m] for m in CORE])
        # Select on actual accuracy like the displayed most-favorable three-reference panel.
        who=external.mean(2).argmax(0);best=external[who,np.arange(len(BUDGETS))]
        for arm in ARMS[:]:
            if not arm.startswith('assignment'):continue
            family=arm.split('_')[-1]
            for ref,other in [('parent',correct[PARENTS[family]]),('row_ablation',correct['row_'+family]),('best_three',best)]:
                delta=correct[arm].astype(float)-other
                regime='symmetric' if case.startswith('sym') else ('asymmetric' if case.startswith('asym') else case)
                for key in set([case,regime]):
                    k=(arm,ref,key)
                    if k not in accum:accum[k]=[np.zeros(len(truth)),0]
                    accum[k][0]+=delta.sum(0);accum[k][1]+=len(delta)
    records=[]
    for (arm,ref,regime),(total,cells) in sorted(accum.items()):
        mean,lo,hi=confidence(total/cells,truth)
        records.append(dict(bank=bank,method=arm,reference=ref,regime=regime,cells=cells,test_count=len(truth),
                     mean_pp=mean,lower_95_pp=lo,upper_95_pp=hi,verified_candidate_scores=checks,
                     uncertainty='paired fixed-history test-image interval, class-stratified normal 95%'))
    dest=folder/'nearest_intervals.csv';tmp=dest.with_suffix('.pending')
    with tmp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n');writer.writeheader();writer.writerows(records)
    tmp.replace(dest);print(bank,checks,len(records),flush=True)


if __name__=='__main__':run(sys.argv[1])
