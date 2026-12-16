"""Evaluate fixed half-pool histories on test and the original training validation fold."""
import pandas as pd
import numpy as np

from half_pool import HERE,BANKS,SEED,STEPS,data,paths,sha,pilot
from noise_transfer import FIXED
from grid_validation import radii,validation

KEY=['bank','condition','half','budget']


def evaluate(b):
    pins=pd.read_csv(HERE/'half_pool_lock.csv')
    _,_,_,eligible,_,test,truth=pilot.validated(b)
    val,targets=validation(b,eligible)
    query=np.vstack([pilot.unit(test),val])
    records=[]
    for h in [0,1]:
        raw,rows,y=data(b,h)
        x=np.ascontiguousarray(pilot.unit(raw),dtype='f')
        for c,v in y.items():
            all_paths=paths(b,h,c)
            for m,a in all_paths.items():
                pin=pins[pins.bank.eq(b)&pins.condition.eq(c)&pins.half.eq(h)&pins.method.eq(m)].iloc[0]
                assert sha(a)==pin.order_digest and sha(rows)==pin.eligible_sha
                assert pin.annotation_sha256==pilot.metadata(b)['annotations'][c][1]
                sim=query@x[a].T
                for n in STEPS:
                    ids=a[:n]
                    index=ids[sim[:,:n].argmax(axis=1)]
                    pred=v[index]
                    records.append(dict(bank=b,condition=c,half=h,method=m,budget=n,seed=0,pool_seed=SEED,
                           eligible_sha=pin.eligible_sha,membership_key=pilot.membership(rows[ids],v[ids]),
                           annotation_sha256=pin.annotation_sha256,one_nn=100*np.mean(pred[:len(test)]==truth),
                           validation=100*np.mean(pred[len(test):]==targets)))
        print(b,h,'verified',flush=True)
    return records


def summarize(t,head):
    rows=[]
    for (b,c,h),g in t.groupby(KEY[:3]):
        q=g.pivot(index='budget',columns='method',values=head)
        assert len(q)==14 and not q.isna().any().any()
        pcs=['pc'+str(r) for r in radii(b)]
        q['fixed']=q['pc'+str(FIXED[b])]
        q['best_pc']=q[pcs].max(axis=1)
        q['originals']=q[['fixed','maxherding','uherding']].max(axis=1)
        q['sweep']=q[['best_pc','maxherding','uherding']].max(axis=1)
        for m in ['poisson','positive','now3','unit']:
            for ref in ['fixed','best_pc','maxherding','uherding','originals','sweep','positive','now3','unit']:
                if m==ref:continue
                delta=(q[m]-q[ref]).round(6)
                rows.append(dict(bank=b,condition=c,half=h,method=m,reference=ref,metric=head,
                                 wins=(delta>0).sum(),ties=(delta==0).sum(),n=len(delta),mean_pp=delta.mean()))
    return rows


if __name__=='__main__':
    d=pd.DataFrame([r for b in BANKS for r in evaluate(b)])
    assert len(d)==1820 and not d.duplicated(KEY+['method']).any()
    assert d.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()
    a=d[d.budget.eq(100)&d.method.isin(['maxherding','uherding'])]
    assert a.groupby(KEY).membership_key.nunique().eq(1).all()
    d.to_csv(HERE/'half_pool_trials.csv',index=False,float_format='%.7f')
    sums=pd.DataFrame(summarize(d,'one_nn')+summarize(d,'validation'))
    sums.to_csv(HERE/'half_pool_summary.csv',index=False,float_format='%.7f')
    cs=sums[sums.method.eq('poisson')&sums.reference.isin(['originals','sweep','positive','unit'])]
    print(cs[cs.metric.eq('one_nn')].pivot(index=['condition','bank','half'],columns='reference',
          values=['wins','mean_pp']).round(3).to_string())
    print(cs.groupby(['metric','condition','reference']).agg({'wins':'sum','mean_pp':'mean'}).round(3))
