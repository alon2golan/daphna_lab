"""One-component insertion of the same feature vote bound into two original selectors."""
import sys
import json
import hashlib
import numpy as np
import pandas as pd
from evidence import HERE,FIXED,inputs,cases,sha,pilot,STEPS,centered,Evidence,weighted
from direct_votes import RADII,changed_graph,max_weight
from noise_report import KEY

def gaussian(b,z,parent,score,method='feature'):
    cache=max_weight.CACHE/b
    assert json.loads((cache/'cache.json').read_text())['rbf_sha256']==max_weight.HASHES[b]
    engine=max_weight.Continuation(cache)
    a=np.load(cache/'first.npy')
    np.testing.assert_array_equal(a,parent[:100])
    for step in range(19):
        w=np.ones(len(z)) if score is None else score(z,a,method)
        picked,gain=engine.query(np.rint(100000*w)/100000,100)
        assert gain.min()>0 and not np.isin(picked,a).any()
        a=np.r_[a,picked]
    return a

def select(b,tag='direct',method='feature',factory=Evidence):
    x,_,_,_,y,frozen,_,_,z,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    pc=frozen if FIXED[b]==RADII[b] else changed_graph(b,x,FIXED[b])
    k=pc.astype(np.int32)
    x=centered(x)
    original=np.load(HERE/f'direct_votes_{b}.npz')
    saved={}
    records=[]
    for kernel in (['pc','mh'] if b in max_weight.HASHES else ['pc']):
        orig=original[kernel+'_clean_unit']
        if kernel=='pc':
            check=weighted(k,z,'unit',orig[:100],weight_fn=lambda z,i,m:np.ones(len(z)))
        else:check=gaussian(b,z,orig,None)
        np.testing.assert_array_equal(check,orig)
        for c in cases(b):
            np.testing.assert_array_equal(orig,original[kernel+'_'+c+'_unit'])
            score=factory(x,lambda ix:y[c][ix])
            if kernel=='pc':a=weighted(k,z,method,orig[:100],weight_fn=score)
            else:a=gaussian(b,z,orig,score,method)
            assert len(np.unique(a))==len(a)==2000 and a.min()>=0 and a.max()<len(x)
            np.testing.assert_array_equal(a[:100],orig[:100])
            saved[kernel+'_'+c]=a
            records.append(dict(bank=b,kernel=kernel,condition=c,order_digest=sha(a),
                            annotation_sha256=ann[c][1],seed=0))
            print(b,kernel,c,len(np.setdiff1d(a[:1400],orig[:1400])),flush=True)
    np.savez_compressed(HERE/f'evidence_{tag}_{b}.npz',**saved)
    pd.DataFrame(records).to_csv(HERE/f'evidence_{tag}_manifest_{b}.csv',index=False)

def lock(tag='direct'):
    pins=pd.concat([pd.read_csv(HERE/f'evidence_{tag}_manifest_{b}.csv') for b in FIXED],ignore_index=True)
    assert len(pins)==14 and not pins.duplicated(['bank','kernel','condition']).any()
    for b in FIXED:
        archive=np.load(HERE/f'evidence_{tag}_{b}.npz')
        for r in pins[pins.bank.eq(b)].itertuples():assert sha(archive[r.kernel+'_'+r.condition])==r.order_digest
    out=pins.to_csv(index=False).encode()
    dest=HERE/f'evidence_{tag}_lock.csv'
    if dest.exists():assert dest.read_bytes()==out
    else:dest.write_bytes(out)
    print('Locked',len(pins),hashlib.sha256(out).hexdigest())

def score(tag='direct',method='feature'):
    pins=pd.read_csv(HERE/f'evidence_{tag}_lock.csv')
    refs=pd.read_csv(HERE/'direct_trials.csv').query('method=="unit"')
    rows=[]
    for b in FIXED:
        x,test,truth,eligible,y,_,_,_,_,ann=inputs(b)
        assert b=='imagenet50' or 'cifar100n' in y
        archive=np.load(HERE/f'evidence_{tag}_{b}.npz')
        control=np.load(HERE/f'direct_votes_{b}.npz')
        for r in pins[pins.bank.eq(b)].itertuples():
            v=y[r.condition]
            name=r.kernel+'_'+r.condition
            a=archive[name]
            assert sha(a)==r.order_digest and ann[r.condition][1]==r.annotation_sha256
            base=control[name+'_unit']
            np.testing.assert_array_equal(a[:100],base[:100])
            sim=test@x[a].T
            for n in STEPS:
                val=100*np.mean(v[a[sim[:,:n].argmax(1)]]==truth)
                rows.append(dict(bank=b,condition=r.condition,budget=n,seed=0,kernel=r.kernel,method=method,
                             annotation_sha256=ann[r.condition][1],membership_key=pilot.membership(eligible[a[:n]],v[a[:n]]),
                             one_nn=val,changed=len(np.setdiff1d(a[:n],base[:n]))))
    t=pd.DataFrame(rows)
    q=t.merge(refs,on=KEY+['seed','kernel','annotation_sha256'],validate='one_to_one')
    assert len(q)==len(t)==280
    first=q[q.budget.eq(100)]
    assert first.membership_key_x.eq(first.membership_key_y).all()
    np.testing.assert_allclose(first.one_nn_x,first.one_nn_y,atol=1e-6)
    t.to_csv(HERE/f'evidence_{tag}_trials.csv',index=False,float_format='%.7f')
    q=q.query('condition=="clean" and budget<=1400')
    print((q.one_nn_x-q.one_nn_y).groupby([q.bank,q.kernel]).mean().round(3))
if __name__=='__main__':
    for b in sys.argv[1:]:
        if b=='lock':lock()
        elif b=='score':score()
        else:select(b)
