"""Stratified paired uncertainty for fixed 1NN comparisons, never treating budgets as iid."""
import numpy as np
import pandas as pd
from direction_interval import HERE,FIXED,RADII,inputs,cases,original,ref_frame,correct,resample
from class_report import comparisons
from evidence import BANKS
from noise_report import KEY

def run(b,aggregate,follow=False,angular=False):
    x,test,truth,eligible,y,_,_,_,_,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    ref=ref_frame(b).assign(bank=b)
    anchor='direction' if RADII[b]==FIXED[b] else 'direction_anchor'
    radius=np.load(HERE/f'{anchor}_{b}.npz')
    fixed=np.load(HERE/f'direction_{b}.npz')
    old=pd.read_csv(HERE/f'{anchor}_raw.csv')
    tuned=pd.read_csv(HERE/'direction_raw.csv')
    previous=np.load(HERE/f'mix_orders_{b}.npz')
    batch=pd.read_csv(HERE/f'mix_scores_{b}.csv').query('geometry=="average3"')
    rows=[]
    groups={'feature':'pilot' if b in BANKS else 'extend','times':'blend' if b in BANKS else 'hold'}
    for c in cases(b):
        def measure(a,d,method):
            p=d[d.bank.eq(b)&d.method.eq(method)&d.condition.eq(c)&d.budget.le(1400)]
            assert len(p)==14 and p.annotation_sha256.eq(ann[c][1]).all()
            return correct(b,eligible,x,test,y[c],truth,a,p.set_index('budget'))
        rivals=[measure(original(b,c,m,eligible),ref,m) for m in ['maxherding','uherding','probcover']]
        rivals.append(measure(radius['pc'],old,'pc'))
        if anchor!='direction':rivals.append(measure(fixed['pc'],tuned,'pc'))
        refs=np.asarray(rivals)
        win=refs[refs.sum(2).argmax(0),np.arange(14)]
        g=aggregate[aggregate.bank.eq(b)&aggregate.condition.eq(c)&aggregate.budget.le(1400)].sort_values('budget')
        np.testing.assert_allclose(100*win.mean(1),g.best3,atol=1e-6)
        base=measure(previous['average3_scalar'],batch,'scalar')
        pred={}
        for m,phase in groups.items():
            a=np.load(HERE/f'evidence_{phase}_{b}.npz')[c+'_'+m]
            pred[m]=measure(a,pd.read_csv(HERE/f'evidence_{phase}_trials.csv'),m)
        diffs=[]
        names=[]
        comparisons_to_make=[('feature',{'best3':win,'scalar':base}),('times',{'best3':win,'scalar':base,'feature':pred['feature']})]
        if follow:
            now=np.load(HERE/f'immediate_orders_{b}.npz')['now3_scalar']
            direct=pd.read_csv(HERE/f'immediate_scores_{b}.csv').query('geometry=="now3"')
            pred['now3']=measure(now,direct,'scalar')
            for m,phase in [('conflict','space'),('keepnn','trust'),('onlyf','overlap'),('meanf','overlap')]:
                path=np.load(HERE/f'evidence_{phase}_{b}.npz')[c+'_'+m]
                pred[m]=measure(path,pd.read_csv(HERE/'vote_trials.csv'),m)
            pred['instantf']=measure(np.load(HERE/f'vote_online_{b}.npz')['ids'],pd.read_csv(HERE/'vote_online.csv'),'instantf')
            comparisons_to_make=[(m,{'best3':win,'times':pred['times']}) for m in ('conflict','keepnn')]
            comparisons_to_make.extend((m,{'best3':win,'scalar':base}) for m in ('onlyf','meanf'))
            comparisons_to_make.append(('instantf',{'best3':win,'now3':pred['now3'],'meanf':pred['meanf']}))
        if angular:
            from angular import orders, parent, winner
            direct=pd.read_csv(HERE/f'immediate_scores_{b}.csv').query('geometry=="now3"')
            graph_ref=measure(parent(b)['now3'],direct,'scalar')
            candidates=orders(b)
            vs=pd.read_csv(HERE/'angular_trials.csv')
            comparisons_to_make=[]
            for m in [winner(),'positive']:
                pred[m]=measure(candidates[m],vs,m)
                comparisons_to_make.append((m,{'best3':win,'now3':graph_ref}))
        for m,rivals in comparisons_to_make:
            for k,other in rivals.items():
                diff=pred[m].astype(int)-other.astype(int)
                names.append((m,k))
                diffs.append(100*diff.mean(axis=0))
        values=np.column_stack(diffs)
        for (m,k),d,(lo,hi) in zip(names,values.T,resample(truth,values)):
            rows.append(dict(bank=b,condition=c,method=m,reference=k,mean_pp=d.mean(),lower=lo,upper=hi,images=len(d)))
        print(b,c,'verified',flush=True)
    return rows

if __name__=='__main__':
    import sys
    q=comparisons()
    if sys.argv[1:]==['angular']:
        data=pd.DataFrame([r for b in BANKS for r in run(b,q,angular=True)])
        assert len(data)==20 and data.lower.le(data.upper).all()
        data.to_csv(HERE/'angular_intervals.csv',index=False,float_format='%.7f')
        print(data.query('condition=="clean" and method=="positive"').round(3).to_string(index=False))
        sys.exit(0)
    if sys.argv[1:]==['follow']:
        data=pd.DataFrame([r for b in BANKS for r in run(b,q,follow=True)])
        assert len(data)==55 and data.lower.le(data.upper).all()
        data.to_csv(HERE/'vote_intervals.csv',index=False,float_format='%.7f')
        print(data.query('condition=="clean" and method=="instantf"').round(3).to_string(index=False))
        sys.exit(0)
    data=pd.DataFrame([r for b in FIXED for r in run(b,q)])
    assert len(data)==45 and data.lower.le(data.upper).all()
    data.to_csv(HERE/'evidence_intervals.csv',index=False,float_format='%.7f')
    print(data.query('condition=="clean" and reference=="best3"').round(3).to_string(index=False))
