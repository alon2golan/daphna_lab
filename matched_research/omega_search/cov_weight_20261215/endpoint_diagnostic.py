"""Measure uncertainty of a chosen image and of the targets that gave it credit."""
import sys
import numpy as np
import pandas as pd
from consensus import HERE,BANKS,Probe,pilot,cases,inputs,make_kernel
from consensus_cpu import history,published


def inspect(b):
    import local_check
    local_check.torch.set_num_threads(1)
    x,_,_,eligible,y,frozen,_,near,z,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    raw=np.load(pilot.local(pilot.CASE[b][1]),mmap_mode='r')[eligible]
    k=make_kernel(b,x,frozen,near,z)
    z=np.ascontiguousarray(z,dtype=float)
    rows=[]
    for c in cases(b):
        a=history(b,c,'calibrated')
        rel=published(b,c,eligible,y[c])
        probe=Probe(b,x,raw,eligible,lambda idx:y[c][idx],z.shape[1])
        support=np.zeros(len(x))
        covered=np.zeros(len(x),dtype=np.int64)
        for start in range(0,1400,100):
            if start:
                u=probe.weights('calibrated',a[:start])
                other=np.setdiff1d(rel[start:start+100],a[:start])
                baseline=u[other].mean()
            for pos,i in enumerate(a[start:start+100]):
                sl=slice(*k.indptr[i:i+2])
                j=k.indices[sl]
                if start:
                    base=np.maximum(k.data[sl]-covered[j],0)/(1+support[j])
                    share=base*u[j]
                    share/=share.sum()
                    rows.append(dict(bank=b,condition=c,start=start,position=pos,seed=0,
                                    membership_key=probe.rows[-1]['membership_key'],annotation_sha256=ann[c][1],
                                    chosen=u[i],targets=share@u[j],unweighted=base@u[j]/base.sum(),
                                    higher=share@(u[j]>u[i]),lost=share@np.maximum(u[j]-u[i],0),
                                    published_new=baseline,published_count=len(other)))
                support+=np.square(z@z[i])
                covered[j]=np.maximum(covered[j],k.data[sl])
    t=pd.DataFrame(rows)
    assert t.notna().all().all() and len(t)==1300*len(cases(b))
    d=t.groupby(['bank','condition','start','seed','membership_key','annotation_sha256'],as_index=False).mean()
    d.drop(columns='position').to_csv(HERE/f'endpoint_profile_{b}.csv',index=False,float_format='%.9f')
    print(d[d.start.ge(400)].groupby('condition')[['chosen','targets','unweighted','higher','lost','published_new']].mean().round(3))


if __name__=='__main__':inspect(sys.argv[1])
