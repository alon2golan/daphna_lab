"""Paired intervals that keep all fourteen predictions of an image together."""
import numpy as np
import pandas as pd
from direction_interval import HERE,FIXED,RADII,inputs,cases,original,ref_frame,correct,controls,resample
from noise_report import KEY

def interval(b):
    x,test,truth,eligible,y,_,_,_,_,ann=inputs(b)
    scores=controls()
    parent='direction' if FIXED[b]==RADII[b] else 'direction_anchor'
    anchor=pd.read_csv(HERE/'direction_anchor_raw.csv')
    anchor=anchor[anchor.bank.eq(b)]
    fine=pd.read_csv(HERE/'direction_raw.csv')
    paths=np.load(HERE/f'{parent}_{b}.npz')
    fixed=np.load(HERE/f'direction_{b}.npz')
    trio=np.load(HERE/f'mix_orders_{b}.npz')
    mix=pd.read_csv(HERE/f'mix_scores_{b}.csv')
    now=np.load(HERE/f'immediate_orders_{b}.npz')
    imm=pd.read_csv(HERE/f'immediate_scores_{b}.csv')
    ref=ref_frame(b)
    results=[]
    for c in cases(b):
        verified={}
        def check(m,sample,d,key):
            d=d[d.method.eq(key)&d.condition.eq(c)&d.budget.le(1400)]
            assert len(d)==14 and d.annotation_sha256.eq(ann[c][1]).all()
            verified[m]=correct(b,eligible,x,test,y[c],truth,sample,d.set_index('budget'))
        names=['maxherding','uherding','probcover','pc','fine_pc']
        for m in names[:3]:
            check(m,original(b,c,m,eligible),ref,m)
        check('fine_pc',fixed['pc'],fine[fine.bank.eq(b)],'pc')
        check('pc',paths['pc'],anchor,'pc')
        check('previous1',paths['directed_scalar'],anchor,'directed_scalar')
        check('previous3',trio['average3_scalar'],mix[mix.geometry.eq('average3')],'scalar')
        pairs=[]
        for s in ('3','1'):
            tag='now'+s
            for m in ('binary','directed','scalar'):
                check(m+s,now[tag+'_'+m],imm[imm.geometry.eq(tag)],m)
            rivals=np.array([verified[r] for r in names+['binary'+s]])
            winner=rivals.sum(2).argmax(0)
            verified['matched'+s]=rivals[winner,np.arange(14)]
            row=scores[scores.bank.eq(b)&scores.condition.eq(c)&scores.budget.le(1400)].sort_values('budget')
            np.testing.assert_allclose(100*verified['matched'+s].mean(1),
                                       np.maximum(row.best3,100*verified['binary'+s].mean(1)),atol=1e-6)
            pairs.extend([(s,r) for r in ['matched','binary','directed','previous']])
        paired=np.column_stack([(verified['scalar'+s].sum(0,dtype=int)-verified[r+s].sum(0,dtype=int))*100/14
                                for s,r in pairs])
        ci=resample(truth,paired)
        for (s,r),d,(lo,hi) in zip(pairs,paired.T,ci):
            results.append(dict(bank=b,condition=c,geometry='now'+s,reference=r,gain=d.mean(),
                lower=lo,upper=hi,better=(d>0).sum(),worse=(d<0).sum(),images=len(d)))
        print(b,c,'verified',flush=True)
    return results

if __name__=='__main__':
    out=pd.DataFrame([row for b in FIXED for row in interval(b)])
    assert len(out)==72
    out.to_csv(HERE/'immediate_intervals.csv',index=False,float_format='%.7f')
    print(out.query('condition=="clean" and reference=="matched"').round(3).to_string(index=False))
