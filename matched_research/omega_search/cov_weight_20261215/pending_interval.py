"""Reuse paired image bootstrap for identical selections and recompute where decisions changed."""
import numpy as np
import pandas as pd
from direction_interval import HERE,FIXED,inputs,cases,original,ref_frame,correct,controls,resample
from noise_report import KEY

def comparisons(b,cs):
    x,test,truth,eligible,y,_,_,_,_,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    scores=controls()
    raw=pd.read_csv(HERE/'pending_trials.csv')
    raw=raw[raw.bank.eq(b)]
    seq=np.load(HERE/f'pending_{b}.npz')
    ref=ref_frame(b).assign(bank=b)
    now=np.load(HERE/f'immediate_orders_{b}.npz')
    imm=pd.read_csv(HERE/f'immediate_scores_{b}.csv').query('geometry=="now3"')
    hist=pd.read_csv(HERE/'direction_anchor_raw.csv')
    fine=pd.read_csv(HERE/'direction_raw.csv')
    older=np.load(HERE/f'direction_anchor_{b}.npz')
    tuned=np.load(HERE/f'direction_{b}.npz')
    result=[]
    for c in cs:
        def get(ids,d,m):
            r=d[d.method.eq(m)&d.condition.eq(c)&d.bank.eq(b)&d.budget.le(1400)]
            assert len(r)==14 and r.annotation_sha256.eq(ann[c][1]).all()
            return correct(b,eligible,x,test,y[c],truth,ids,r.set_index('budget'))
        rivals=[get(original(b,c,m,eligible),ref,m) for m in ('maxherding','uherding','probcover')]
        rivals.extend([get(older['pc'],hist,'pc'),get(tuned['pc'],fine,'pc'),get(now['now3_binary'],imm,'binary')])
        rivals=np.asarray(rivals)
        matched=rivals[rivals.sum(2).argmax(0),np.arange(14)]
        s=scores[scores.bank.eq(b)&scores.condition.eq(c)&scores.budget.le(1400)].sort_values('budget')
        np.testing.assert_allclose(100*matched.mean(1),np.maximum(s.best3,100*rivals[-1].mean(1)),atol=1e-6)
        control=get(seq[c+'_now3'],raw,'now3')
        new=get(seq[c+'_pending'],raw,'pending')
        diffs=np.column_stack([(new.sum(0,dtype=int)-r.sum(0,dtype=int))*100/14 for r in (matched,control)])
        for k,d,(lo,hi) in zip(['matched','now3'],diffs.T,resample(truth,diffs)):
            result.append(dict(bank=b,condition=c,reference=k,gain=d.mean(),lower=lo,upper=hi))
    return result

if __name__=='__main__':
    pins=pd.read_csv(HERE/'pending_lock.csv').query('method=="guard"')
    old=pd.read_csv(HERE/'immediate_intervals.csv').query('geometry=="now3" and reference=="matched"')
    rows=[]
    for b in FIXED:
        t=pins[pins.bank.eq(b)]
        active=t[t.correct.gt(50)].condition.tolist()
        if active:rows.extend(comparisons(b,active))
        for c in t[t.correct.le(50)].condition:
            a=old[old.bank.eq(b)&old.condition.eq(c)].iloc[0]
            rows.extend([dict(bank=b,condition=c,reference='matched',gain=a.gain,lower=a.lower,upper=a.upper),
                         dict(bank=b,condition=c,reference='now3',gain=0,lower=0,upper=0)])
    u=pd.DataFrame(rows)
    assert len(u)==18
    u.to_csv(HERE/'pending_ci.csv',index=False,float_format='%.7f')
    print(u[u.condition.eq('clean')].round(3).to_string(index=False))
