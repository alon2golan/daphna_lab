"""Are clean and human-label gains driven by a few correlated budget points?"""
import numpy as np
import pandas as pd
from direction_anchor import HERE,FIXED,RADII,inputs,pilot,METHODS
from transfer_cpu import orders,ref_frame
from transfer_votes import PINS
from noise_report import controls
from direction_cpu import cases
from spread_uncertainty import resample

def original(b,c,m,eligible):
    if b=='imagenet50' and m=='probcover':
        # The later long-budget cache uses a different ball. Recover the native archive used by ref_frame.
        from bank import histories
        return histories(b,eligible)['probcover']
    if m=='probcover' and b not in PINS:
        return np.load(pilot.ABL/f'long_grid/orders/{b}/probcover.npz')['ids']
    return orders(b,c,m)

def correct(b,eligible,x,test,v,truth,sel,expected):
    assert len(sel)>=1400 and len(np.unique(sel[:1400]))==1400
    path=test @ x[sel[:1400]].T
    result=[]
    for n in range(100,1401,100):
        selected=sel[:n]
        check=expected.loc[n]
        assert check.membership_key==pilot.membership(eligible[selected],v[selected])
        pred=v[selected[path[:,:n].argmax(axis=1)]]
        hits=pred==truth
        assert abs(hits.mean()*100-check.one_nn)<1e-6
        result.append(hits)
    return np.array(result)

def interval(b):
    x,test,truth,eligible,y,_,_,_,_,ann=inputs(b)
    scores=controls()
    base=pd.read_csv(HERE/'direction_anchor_raw.csv')
    source=pd.read_csv(HERE/'direction_raw.csv')
    names=['maxherding','uherding','probcover','pc','fine_pc']
    parent='direction' if FIXED[b]==RADII[b] else 'direction_anchor'
    paths=np.load(HERE/f'{parent}_{b}.npz')
    ref=ref_frame(b)
    results=[]
    for c in cases(b):
        verified={}
        for m in [*names,'directed',*METHODS]:
            key=m
            if m in names[:3]:
                sample=original(b,c,m,eligible)
                d=ref
            elif m=='fine_pc':
                key='pc'
                d=source[source.bank.eq(b)]
                sample=np.load(HERE/f'direction_{b}.npz')['pc']
            else:
                sample=paths[key]
                d=base[base.bank.eq(b)]
            d=d[d.method.eq(key)&d.condition.eq(c)&d.budget.le(1400)]
            assert len(d)==14 and d.annotation_sha256.eq(ann[c][1]).all()
            verified[m]=correct(b,eligible,x,test,y[c],truth,sample,d.set_index('budget'))
        rivals=np.array([verified[m] for m in names])
        winner=rivals.sum(2).argmax(0)
        verified['best3']=rivals[winner,np.arange(14)]
        row=scores[scores.bank.eq(b)&scores.condition.eq(c)&scores.budget.le(1400)].sort_values('budget')
        np.testing.assert_allclose(100*verified['best3'].mean(1),row.best3,atol=1e-6)
        # Hold the measured winning reference at each budget fixed. All budgets from
        # a given test image stay together, including those with a correct prediction in both arms.
        contrasts=[(m,r) for m in METHODS for r in ['best3','pc','directed']]
        paired=np.column_stack([(verified[m].sum(0,dtype=int)-verified[r].sum(0,dtype=int))*100/14
                                for m,r in contrasts])
        ci=resample(truth,paired)
        for (m,r),d,(lo,hi) in zip(contrasts,paired.T,ci):
            results.append(dict(bank=b,condition=c,method=m,reference=r,gain=d.mean(),
                lower=lo,upper=hi,better=(d>0).sum(),worse=(d<0).sum(),images=len(d)))
        print(b,c,'verified',flush=True)
    return results

if __name__=='__main__':
    out=pd.DataFrame([row for b in ['imagenet50',*[k for k in FIXED if k!='imagenet50']] for row in interval(b)])
    assert len(out)==54
    out.to_csv(HERE/'direction_intervals.csv',index=False,float_format='%.7f')
    print(out.query('condition=="clean" and reference=="best3"').round(3).to_string(index=False))
