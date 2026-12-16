"""Use only the parent labels that were revealed before and after each selected batch."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from consensus import HERE,STORE,PIN,pilot,BANKS,cases
from consensus_cpu import history


def auc(y,score):
    positives=y.sum()
    if positives==0 or positives==len(y):return np.nan
    return (rankdata(score)[y].sum()-positives*(positives+1)/2)/(positives*(len(y)-positives))


def profile(b):
    raw,near,graph,eligible,y,_,_=pilot.validated(b)
    del raw,near,graph
    assert b=='imagenet50' or 'cifar100n' in y
    out=[]
    for c in cases(b):
        for m in ['calibrated','shared_unc','center_unc']:
            if m=='calibrated':a=history(b,c,m)
            else:
                import endpoint
                a=endpoint.history(b,c,m)
            previous=None
            for n in range(100,1400,100):
                ids=a[:n]
                key=pilot.membership(eligible[ids],y[c][ids])
                with np.load(STORE/b/(key+'.npz')) as f:
                    assert str(f['pin'])==PIN
                    np.testing.assert_array_equal(ids,f['ids'])
                    np.testing.assert_array_equal(y[c][ids],f['observed'])
                    leader,u=f['leader'],f['margin']
                if previous is not None:
                    old,v=previous
                    flip=old!=leader
                    avg=(u+v)/2
                    signed=avg+flip*(1-np.maximum(v,u))
                    ix=a[n:n+100]
                    changed=flip[ix]
                    error=y[c][ix]!=leader[ix]
                    out.append(dict(bank=b,condition=c,budget=n+100,method=m,seed=0,annotation_sha256=pilot.metadata(b)['annotations'][c][1],
                                membership_key=key,flip_all=flip.mean(),flip_chosen=changed.sum(),error=error.sum(),
                                error_flip=np.sum(error&changed),auc=auc(error,u[ix]),auc_average=auc(error,avg[ix]),
                                auc_signed=auc(error,signed[ix]),uncertainty=u[ix].mean(),previous=v[ix].mean()))
                previous=(leader,u)
    return out


if __name__=='__main__':
    t=pd.DataFrame([r for b in BANKS for r in profile(b)])
    assert len(t)==180
    t.to_csv(HERE/'temporal_profile.csv',index=False,float_format='%.9f')
    a=t.groupby(['bank','condition','method'])
    s=a[['flip_chosen','error','error_flip']].sum()
    d=s[['flip_chosen']].copy()
    d['risk_flip']=s.error_flip/s.flip_chosen
    d['risk_stable']=(s.error-s.error_flip)/(1200-s.flip_chosen)
    print(d.join(a[['auc','auc_average','auc_signed','uncertainty']].mean()).round(3).to_string())
