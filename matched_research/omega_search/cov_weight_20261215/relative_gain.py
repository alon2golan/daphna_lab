"""A target weight for the complete Gaussian MaxHerding kernel."""
import sys
import json
import numpy as np
import pandas as pd
import max_weight
from links import inputs, HERE, pilot
from noise_transfer import score

METHODS=['normalized','mh_disagreement','relative_votes']
BANKS=['byol','simclr','imagenet50']

def weights(vote,coverage):
    gap=1.-np.asarray(coverage,dtype=np.float64)
    return np.divide(vote,gap,out=np.zeros_like(gap),where=gap>0)

def order(b,x,near,labels,method,base):
    cache=max_weight.CACHE/b
    engine=max_weight.Continuation(cache)
    ids=np.load(cache/'first.npy')
    np.testing.assert_array_equal(ids,base[:100])
    nearest=np.zeros(len(x),int)
    best=np.full(len(x),-np.inf)
    for n in range(100,2000,100):
        vote=np.ones(len(x))
        if method in ('mh_disagreement','relative_votes'):
            scores=x@x[ids[-100:]].T
            k=scores.argmax(axis=1)
            top=scores[np.arange(len(x)),k]
            nearest=np.where(top>best,k+n-100,nearest)
            best=np.maximum(best,top)
            vote=pilot.weight('pc_every_vote',x,near,None,None,nearest,ids,labels[ids])
        w=weights(vote,engine.coverage) if method in ('normalized','relative_votes') else vote
        if not w[~engine.acquired].any():
            w=np.ones(len(x))
        batch,gains=engine.query(w,100)
        assert gains.min()>0
        ids=np.r_[ids,batch]
    assert len(ids)==len(np.unique(ids))==2000
    return ids

def run(b):
    x,test,truth,eligible,y,_,_,near,_,annotations=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    assert json.loads((max_weight.CACHE/b/'cache.json').read_text())['rbf_sha256']==max_weight.HASHES[b]
    base=np.load(pilot.ABL/f'long_grid/orders/{b}/maxherding.npz')['ids'][:2000]
    np.testing.assert_array_equal(base,order(b,x,near,None,'unit',base))
    print(b,'2,000 matched MaxHerding labels',flush=True)
    normalized=order(b,x,near,None,'normalized',base)
    paths={}
    rows=[]
    for c,v in y.items():
        for m in METHODS:
            ids=normalized if m=='normalized' else order(b,x,near,v,m,base)
            paths[c+'_'+m]=ids
            for row in score(b,c,m,0,ids,base,eligible,v,annotations,x,test,truth):
                del row['radius']
                rows.append(row)
            print(b,c,m,len(rows),flush=True)
    pd.DataFrame(rows).to_csv(HERE/f'relative_gain_{b}.csv',index=False,float_format='%.7f')
    np.savez_compressed(HERE/f'relative_gain_{b}.npz',**paths)

if __name__=='__main__':
    for b in sys.argv[1:]:run(b)
