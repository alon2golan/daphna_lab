"""Dynamic rank of the best labeled representative in each Gaussian column."""
import sys
import numpy as np
import json
from peer_advantage import max_weight, inputs, pilot, geometry, choose, evaluate
from relative_gain import weights

METHODS=['mh_hit_rank','mh_miss_rank','mh_relative_rank']

def probability(count,n,m):
    count=np.asarray(count,dtype=float)
    with np.errstate(divide='ignore'):
        return -np.expm1(m*np.log1p(-count/n))

def count_better(engine):
    # The archive contains every entry above the initial maximum. That maximum never decreases.
    cols=engine.columns
    mask=engine.values>engine.coverage[cols]
    return np.bincount(cols[mask],minlength=len(engine.coverage))

def rank_order(bank,method,base):
    engine=max_weight.Continuation(max_weight.CACHE/bank)
    ids=base[:100]
    for n in range(100,2000,100):
        count=count_better(engine)
        assert (count[ids]==0).all()
        if n==100:assert count.sum()==len(engine.columns)
        p=probability(count,len(count),n)
        w={'mh_hit_rank':p,'mh_miss_rank':1-p,'mh_relative_rank':weights(p,engine.coverage)}[method]
        batch,gains=engine.query(w,100)
        assert gains.min()>0
        ids=np.r_[ids,batch]
    return ids

def run(b):
    x,test,truth,eligible,y,frozen,_,_,_,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    _,_,pc=geometry(b,x,frozen)
    assert json.loads((max_weight.CACHE/b/'cache.json').read_text())['rbf_sha256']==max_weight.HASHES[b]
    mh=np.load(pilot.ABL/f'long_grid/orders/{b}/maxherding.npz')['ids'][:2000]
    np.testing.assert_array_equal(choose(b,np.ones(len(x))),mh)
    paths={'maxherding':mh,'fine_pc':pc}
    for m in METHODS:
        paths[m]=rank_order(b,m,mh)
        print(b,m,'complete',flush=True)
    evaluate('beat_random',b,paths,mh,pc,x,test,truth,eligible,y,ann)

if __name__=='__main__':
    for bank in sys.argv[1:]:
        if bank=='report':
            from advantage_report import report
            report('beat_random',METHODS)
        else:run(bank)
