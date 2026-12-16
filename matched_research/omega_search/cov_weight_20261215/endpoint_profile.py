"""Compare later choices under the same parent teacher and training feature space."""
import numpy as np
import pandas as pd
from consensus import STORE,PIN,pilot,HERE,inputs,BANKS,cases
from consensus_cpu import history,published
import endpoint


def summarize(b):
    x,_,_,eligible,y,_,_,near,_,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    incoming=np.bincount(near.ravel(),minlength=len(x))
    rows=[]
    for c in cases(b):
        parent=history(b,c,'calibrated')
        paths={m:endpoint.history(b,c,m) for m in endpoint.RULES}
        paths['calibrated']=parent
        paths['published']=published(b,c,eligible,y[c])
        for start in range(100,1400,100):
            prior=parent[:start]
            key=pilot.membership(eligible[prior],y[c][prior])
            with np.load(STORE/b/(key+'.npz')) as cache:
                np.testing.assert_array_equal(cache['ids'],prior)
                np.testing.assert_array_equal(y[c][prior],cache['observed'])
                assert str(cache['pin'])==PIN
                u=cache['margin']
            for m,order in paths.items():
                batch=np.setdiff1d(order[start:start+100],prior)
                assert len(batch)>0
                rows.append(dict(bank=b,condition=c,budget=start+100,method=m,seed=0,
                                 parent_key=key,annotation_sha256=ann[c][1],n=len(batch),
                                 uncertainty=u[batch].mean(),incoming=incoming[batch].mean(),
                                 proximity=(x[batch]@x[prior].T).max(1).mean()))
    return rows


if __name__=='__main__':
    t=pd.DataFrame([r for b in BANKS for r in summarize(b)])
    assert len(t)==260 and t.groupby(['bank','condition','budget']).parent_key.nunique().eq(1).all()
    d=pd.concat([pd.read_csv(HERE/f'endpoint_profile_{b}.csv') for b in BANKS])
    d['budget']=d.start+100
    x=t.merge(d,on=['bank','condition','budget','annotation_sha256'],validate='many_to_one')
    assert len(x)==len(t)
    for m,col in [('published','published_new'),('calibrated','chosen')]:
        g=x[x.method.eq(m)]
        np.testing.assert_allclose(g.uncertainty,g[col],atol=1.e-7)
    t.to_csv(HERE/'endpoint_comparison.csv',index=False,float_format='%.9f')
    s=t.query("budget>=500 and condition=='clean'")
    print(s.groupby(['bank','method'])[['n','uncertainty','incoming','proximity']].mean().round(3))
