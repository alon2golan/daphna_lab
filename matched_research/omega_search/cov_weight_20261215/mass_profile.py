"""Trace which validation/test rows and which training neighborhoods drive a difference."""
import numpy as np
import pandas as pd
from mass_balance import inputs,HERE,ALL,history,normalizer,validation,cases


def measure(b):
    x,test,truth,e,y,_,_,_,z,_=inputs(b)
    val,clean=validation(b,e)
    degree=normalizer(z)
    assert b=='imagenet50' or 'cifar100n' in y
    rows=[]
    for c in cases(b):
        # A diagnostic of frozen acquisition orders. All selector runs use
        # the same training feature bank independent of observed labels.
        for split,query,target in [('validation',val,clean),('test',test,truth)]:
            ref=history(b,'now3')
            candidate=history(b,'source')
            paths=np.unique(np.r_[ref[:1400],candidate[:1400]])
            sim=query@x[paths].T
            def nearest(ids):
                return ids[sim[:,np.searchsorted(paths,ids)].argmax(1)]
            for n in range(100,1401,100):
                pa=nearest(ref[:n])
                pb=nearest(candidate[:n])
                da,db=degree[pa],degree[pb]
                matches=(y[c][pb]==target).astype(float)-(y[c][pa]==target)
                for region,mask in [('all',np.ones(len(da),bool)),('broad',db>3),('other',db<=3)]:
                    rows.append(dict(bank=b,condition=c,split=split,budget=n,region=region,
                                  fraction=mask.mean(),change=100*matches[mask].sum()/len(target),
                                  center_degree=degree[candidate[:n]].mean(),old_degree=degree[ref[:n]].mean(),
                                  changed=np.mean(pa!=pb),new_broad=np.mean((da<=3)&(db>3)),old_broad=np.mean((da>3)&(db<=3)),
                                  diff_count=np.sum(matches[mask]!=0)))
    return rows


if __name__=='__main__':
    t=pd.DataFrame([r for b in ALL for r in measure(b)])
    for tag in ('validation','test'):
        truth=pd.read_csv(HERE/('mass_balance_'+('trials' if tag=='test' else tag)+'.csv'))
        keys=['bank','condition','budget']
        base=truth.pivot(index=keys,columns='method',values='one_nn')
        audit=t[t.split.eq(tag)&t.region.eq('all')].merge(base,on=keys,validate='one_to_one')
        assert len(audit)==len(t[t.split.eq(tag)&t.region.eq('all')])
        np.testing.assert_allclose(audit.source-audit.now3,audit.change,atol=1e-6)
    t.to_csv(HERE/'mass_profile.csv',index=False,float_format='%.8f')
    print(t.query("condition=='clean'").pivot_table(index=['bank','split'],columns='region',values='change').round(3))
