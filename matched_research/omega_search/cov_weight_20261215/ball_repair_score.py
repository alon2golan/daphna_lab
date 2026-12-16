"""Fixed order scoring with separate synthetic and fixed human conditions."""
import numpy as np
import pandas as pd
from ball_repair import sha,pilot,HERE,inputs,BANKS,RULES,PARENTS,FIXED
from class_report import comparisons,KEY,stats

PARENT={'pc':'fine_pc','mh':'maxherding'}


def score_bank(b):
    x,test,truth,eligible,y,_,_,_,_,ann=inputs(b)
    pins=pd.read_csv(HERE/'ball_repair_lock.csv')
    a=np.load(HERE/f'ball_repair_{b}.npz')
    out=[]
    assert len(y)==(9 if b=='imagenet50' else 10)
    assert b=='imagenet50' or 'cifar100n' in y
    for row in pins[pins.bank.eq(b)].itertuples():
        name=row.kernel+'_'+row.method
        ids=a[name]
        base=a[row.kernel+'_unit']
        assert sha(ids)==row.order_digest and row.feature_sha256==pilot.metadata(b)['feature_sha256']
        sim=test@x[ids].T
        for n in range(100,2001,100):
            s=ids[:n]
            pred=s[sim[:,:n].argmax(1)]
            diff=len(np.setdiff1d(s,base[:n]))
            for c,v in y.items():
                out.append(dict(bank=b,condition=c,budget=n,kernel=row.kernel,method=row.method,seed=0,
                       annotation_sha256=ann[c][1],membership_key=pilot.membership(eligible[s],v[s]),
                       one_nn=100*np.mean(v[pred]==truth),changed=diff))
    return out


def check(t):
    assert len(t)==4640 and t.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()
    assert t.changed.between(0,t.budget-100).all() and t.seed.eq(0).all()
    assert t.groupby(['bank','kernel','method','budget']).changed.nunique().eq(1).all()
    assert t[t.budget.eq(100)].groupby(KEY+['kernel']).membership_key.nunique().eq(1).all()
    assert not t.duplicated(KEY+['kernel','method']).any()
    u=t[t.method.eq('unit')]
    data=pd.read_csv(HERE/'direct_trials.csv').query("method=='unit'")
    first=u.merge(data,on=KEY+['kernel','method','membership_key','annotation_sha256','seed'],validate='one_to_one')
    assert len(first)==200
    np.testing.assert_allclose(first.one_nn_x,first.one_nn_y,atol=1e-6)
    controls=comparisons()
    res=[]
    for family,parent in PARENT.items():
        frame=t[t.kernel.eq(family)].pivot(index=KEY,columns='method',values='one_nn').reset_index()
        q=frame.merge(controls[KEY+[parent,'originals','with_npc','extended','now3']],on=KEY,validate='one_to_one')
        assert len(q)==580
        np.testing.assert_allclose(q.unit,q[parent],atol=1e-6)
        out=stats(q,'1NN',RULES,['unit','originals','with_npc','extended','now3','quality','miss'],[1400,2000])
        res.extend(dict(x,kernel=family) for x in out)
    return pd.DataFrame(res)


def summary(s):
    d=s[s.limit.eq(1400)&s.reference.isin(['unit','originals'])].copy()
    d['regime']=d.condition.str.replace(r'\d+$','',regex=True)
    print(d.groupby(['kernel','method','regime','reference']).agg({'wins':'sum','mean_pp':'mean'}).unstack().round(3).to_string())


if __name__=='__main__':
    t=pd.DataFrame([r for b in BANKS for r in score_bank(b)])
    s=check(t)
    t.to_csv(HERE/'ball_repair_trials.csv',index=False,float_format='%.7f')
    s.to_csv(HERE/'ball_repair_summary.csv',index=False,float_format='%.7f')
    summary(s)
