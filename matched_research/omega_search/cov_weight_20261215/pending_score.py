"""Compare the same immediate control and its observed-class refinement."""
import numpy as np
import pandas as pd
from class_votes import HERE,FIXED,inputs,sha,pilot,STEPS,cases,validation
from noise_report import controls,KEY

def evaluate(b):
    x,test,truth,eligible,y,_,_,_,_,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    val,goal=validation(b,eligible)
    pins=pd.read_csv(HERE/'pending_lock.csv')
    ids=np.load(HERE/f'pending_{b}.npz')
    result=[]
    for r in pins[pins.bank.eq(b)].itertuples():
        v=y[r.condition]
        assert ann[r.condition][1]==r.annotation_sha256
        a=ids[r.condition+'_'+r.method]
        parent=ids[r.condition+'_now3']
        assert sha(a)==r.order_digest and len(np.unique(a))==2000 and r.condition in cases(b)
        sim=test@x[a].T
        valid=val@x[a[:1400]].T
        for n in STEPS:
            pred=v[a[sim[:,:n].argmax(1)]]
            check=100*np.mean(v[a[valid[:,:n].argmax(1)]]==goal) if n<=1400 else np.nan
            result.append(dict(bank=b,condition=r.condition,budget=n,method=r.method,correct=r.correct,
                               one_nn=100*np.mean(pred==truth),validation=check,seed=0,
                               membership_key=pilot.membership(eligible[a[:n]],v[a[:n]]),
                               annotation_sha256=r.annotation_sha256,changed=len(np.setdiff1d(a[:n],parent[:n]))))
    print(b,len(result),flush=True)
    return result

def report():
    t=pd.DataFrame([r for b in FIXED for r in evaluate(b)])
    old=pd.read_csv(HERE/'immediate_raw.csv').query('geometry=="now3" and method=="scalar"')
    verify=t[t.method.eq('now3')|t.budget.eq(100)].merge(old,on=KEY+['membership_key','seed','annotation_sha256'],validate='many_to_one')
    assert len(t)==540 and len(verify)==198
    np.testing.assert_allclose(verify.one_nn_x,verify.one_nn_y,atol=1e-6)
    valid=pd.read_csv(HERE/'immediate_val.csv')
    v=t.query('budget<=1400 and method=="now3"').merge(valid,on=KEY,validate='one_to_one')
    assert len(v)==126
    np.testing.assert_allclose(v.validation,v.now3_scalar,atol=1e-6)
    a=controls()
    a['originals']=a[['best3','published']].max(axis=1)
    q=t.query('budget<=1400').pivot(index=KEY,columns='method',values='one_nn').reset_index().merge(a[KEY+['originals']],on=KEY,validate='one_to_one')
    assert len(q)==126
    t.to_csv(HERE/'pending_trials.csv',index=False,float_format='%.7f')
    for (b,c),g in q.groupby(KEY[:2]):
        d=(g.pending-g.originals).round(6)
        print(b,c,'wins',d.gt(0).sum(),'mean',round(d.mean(),3),'vs immediate',round((g.pending-g.now3).mean(),3),'guard',round((g.guard-g.originals).mean(),3))
if __name__=='__main__':report()
