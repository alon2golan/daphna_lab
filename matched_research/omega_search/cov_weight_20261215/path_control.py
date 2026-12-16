"""Score the two path-coverage controls at exactly the radii used in the paired tests."""
import hashlib
import numpy as np
import pandas as pd
from path_importance import FIXED, RADII
from peer_diversity import ALL, BANKS, HERE, KEY, PAIR, inputs, pilot, sha, stats, comparisons

MATCH={'path_self':'fermat3_self','path_open':'fermat3'}


def freeze():
    rows=[]
    for b in ALL:
        a=np.load(HERE/f'path_reach_{b}.npz')
        assert float(a['radius'])==FIXED[b]/1000 and np.all(a['reach']>=a['degree'])
        for m in MATCH:
            ids=a[m]
            assert len(ids)==len(np.unique(ids))==2000 and ids.min()>=0 and ids.max()<len(a['reach'])
            rows.append(dict(bank=b,method=m,radius=float(a['radius']),order_digest=sha(ids)))
    blob=pd.DataFrame(rows).to_csv(index=False).encode()
    path=HERE/'path_control_lock.csv'
    if path.exists():assert path.read_bytes()==blob
    else:path.write_bytes(blob)
    print(hashlib.sha256(blob).hexdigest(),flush=True)


def score(b):
    x,test,truth,e,y,_,_,_,_,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    a=np.load(HERE/f'path_reach_{b}.npz')
    rows=[]
    for m in MATCH:
        sim=test@x[a[m]].T
        for n in range(100,2001,100):
            ids=a[m][:n]
            nearest=ids[sim[:,:n].argmax(axis=1)]
            for c,v in y.items():
                rows.append(dict(bank=b,condition=c,method=m,budget=n,seed=0,
                    annotation_sha256=ann[c][1],membership_key=pilot.membership(e[ids],v[ids]),
                    one_nn=100*np.mean(v[nearest]==truth)))
    t=pd.DataFrame(rows)
    if float(a['radius'])==RADII.get(b,.65):
        other=pd.read_csv(HERE/f'fermat_{b}.csv')
        replay=t.assign(method=t.method.map(MATCH)).merge(other,on=PAIR,validate='one_to_one')
        assert len(replay)==len(t)
        np.testing.assert_allclose(replay.one_nn_x,replay.one_nn_y,atol=1.e-6)
    return t


def main():
    freeze()
    t=pd.concat([score(b) for b in ALL],ignore_index=True)
    assert len(t)==1960
    t.to_csv(HERE/'path_control_trials.csv',index=False,float_format='%.7f')
    g=t.pivot(index=KEY,columns='method',values='one_nn').reset_index()
    g=g.merge(comparisons()[KEY+['fine_pc','originals','extended']],on=KEY,validate='one_to_one')
    assert len(g)==980
    out=pd.DataFrame(stats(g,'1NN',list(MATCH),['fine_pc','originals','extended'],[1400,2000]))
    out.to_csv(HERE/'path_control_summary.csv',index=False,float_format='%.7f')
    print(out.query("limit==1400 and condition=='clean' and reference=='originals'").round(3).to_string(index=False))


if __name__=='__main__':main()
