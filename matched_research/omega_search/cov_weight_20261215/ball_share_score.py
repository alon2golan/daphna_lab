"""Pair every Gaussian trial to the correct original 1NN controls and validation geometry."""
import sys
import numpy as np
import pandas as pd
from peer_diversity import PAIR, KEY, comparisons, stats
from grid_validation import validation
from ball_share import HERE,BANKS,NEW,CLEAN,NOISY,paths,lock,pilot,inputs,sha


def measure(b):
    x,test,truth,e,y,_,_,_,_,ann=inputs(b)
    val,yval=validation(b,e)
    assert b=='imagenet50' or 'cifar100n' in y
    pin=pd.read_csv(HERE/'ball_share_lock.csv').set_index(['bank','condition','method'])
    rows=[]
    cache={}
    for c,v in y.items():
        data=paths(b,c)
        for m,a in data.items():
            assert pin.loc[(b,c,m),'order_digest']==sha(a)
            if m not in cache:
                t=test@x[a].T
                valid=val@x[a[:1400]].T
                nn={n:a[t[:,:n].argmax(1)] for n in range(100,2001,100)}
                check={n:a[valid[:,:n].argmax(1)] for n in range(100,1401,100)}
                if m in ['maxherding',*CLEAN]:cache[m]=(nn,check)
            else:nn,check=cache[m]
            for n,idx in nn.items():
                ids=a[:n]
                row=dict(bank=b,condition=c,method=m,budget=n,seed=0,annotation_sha256=ann[c][1],
                         membership_key=pilot.membership(e[ids],v[ids]),
                         changed=len(np.setdiff1d(ids,data['maxherding'][:n])),one_nn=100*np.mean(v[idx]==truth))
                if n<=1400:row['valid_nn']=100*np.mean(v[check[n]]==yval)
                rows.append(row)
    t=pd.DataFrame(rows)
    for stem,method,n in [('relative_gain_'+b,None,40),('mass_direct_trials','unit',20)]:
        prev=pd.read_csv(HERE/(stem+'.csv'))
        if method:prev=prev.query("kernel=='mh' and method=='unit'").assign(method='maxherding')
        checked=t.merge(prev,on=PAIR,validate='one_to_one')
        assert len(checked)==n*len(y)
        np.testing.assert_allclose(checked.one_nn_x,checked.one_nn_y,atol=1.e-6)
    print(b,len(t),'paired',flush=True)
    return t


def main():
    lock()
    t=pd.concat([measure(b) for b in BANKS])
    assert len(t)==3480 and t.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()
    assert t.changed.between(0,t.budget-100).all()
    assert t.valid_nn.notna().equals(t.budget.le(1400))
    q=t.pivot(index=KEY,columns='method',values='one_nn').reset_index()
    refs=['maxherding','fine_pc','uherding','published','originals','npc','with_npc','extended','budget_oracle']
    q=q.merge(comparisons()[KEY+refs],on=KEY,validate='one_to_one',suffixes=('','_ref'))
    assert len(q)==580
    np.testing.assert_allclose(q.maxherding,q.maxherding_ref,atol=1.e-6)
    t[t.budget.le(1400)].drop(columns='one_nn').to_csv(HERE/'ball_share_validation.csv',index=False,float_format='%.7f')
    t.drop(columns='valid_nn').to_csv(HERE/'ball_share_trials.csv',index=False,float_format='%.7f')
    s=pd.DataFrame(stats(q,'1NN',NEW,[*refs,'mh_disagreement','relative_votes'],[1400,2000]))
    s.to_csv(HERE/'ball_share_summary.csv',index=False,float_format='%.7f')
    f=s[s.reference.isin(['originals','maxherding','relative_votes'])&s.limit.eq(1400)]
    print(f.groupby([f.condition.str.rstrip('02345'),'method','reference']).agg(w=('wins','sum'),
        mean=('mean_pp','mean')).round(3).unstack().to_string())
    for m in NEW:
        for regime in ('clean','sym','asym'):
            part=f[f.reference.eq('originals')&f.condition.str.startswith(regime)&f.method.eq(m)]
            assert len(part)==(3 if regime=='clean' else 12)
            print(m,regime,'advance',bool((part.wins.ge(12)&part.mean_pp.ge(.5)).all()))


if __name__=='__main__':main()
