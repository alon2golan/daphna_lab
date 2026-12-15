"""Check matching and the graph operators independently of the measurement scripts."""
from scipy.sparse import csr_matrix
import numpy as np
import pandas as pd
from popularity import votes, fraction
from pool_check import subset, neighbors, BANKS, HERE, SEEDS
from transfer_table import ARMS, EXTRA

def test():
    rng=np.random.default_rng(88)
    x=rng.normal(size=(113,24))
    x/=np.linalg.norm(x,axis=1)[:,None]
    rows=np.sort(rng.choice(len(x),90,replace=False))
    pairs=x[rows]@x[rows].T
    np.fill_diagonal(pairs,-np.inf)
    near=subset(neighbors(x),rows)
    np.testing.assert_array_equal(near,np.argsort(-pairs,axis=1)[:,:13])
    g=csr_matrix((pairs>.3)|np.eye(len(rows),dtype=bool))
    h,_=fraction.support(g,near)
    for a in (g,h):
        dense=a.toarray().astype(float)
        omega=(dense/dense.sum(axis=1,keepdims=True)).sum(axis=0)
        np.testing.assert_allclose(votes(a),omega)
        scores=(dense*np.rint(omega*100000)[None,:]*100000).astype(np.int64)
        assert scores.max()>2**31
        seq=fraction.lazy(csr_matrix(scores),np.array([],int),17)
        covered=np.zeros(len(scores),np.int64)
        for cursor,i in enumerate(seq):
            delta=np.maximum(0,scores-covered).sum(1)
            delta[seq[:cursor]]=-1
            assert delta.argmax()==i,(cursor,i,delta.argmax(),delta.max())
            covered=np.maximum(covered,scores[i])
    for b in BANKS:
        extra=b in EXTRA
        d=pd.read_csv(HERE/f'pool_{b}.csv')
        scores=pd.read_csv(HERE/('transfer_extra.csv' if extra else 'spread.csv'))
        assert d.groupby('condition').annotation_sha256.nunique().eq(1).all()
        if b!='imagenet50':
            assert d[d.condition.eq('cifar100n')].annotation_sha256.unique().tolist()==[
                'fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319']
        with np.load(HERE/f'pool_{b}.npz') as q:
            for seed in SEEDS:
                n=57847 if b=='imagenet50' else 45000
                pool=np.random.default_rng(seed).choice(n,int(.8*n),replace=False)
                for m in ('plain','cold_source','cold_spread'):
                    ids=q[f'{seed}_{m}']
                    assert len(np.unique(ids))==len(ids)==1400 and np.isin(ids,pool).all()
        tag='transfer' if extra else 'coherence'
        raw=pd.read_csv(HERE/f'{tag}_{b}.csv')
        fixed=raw[raw.method.eq('cold_source')].copy()
        assert fixed[fixed.budget.eq(100)].changed.gt(0).all()
        joined=fixed.merge(scores,on=['bank','condition','budget','radius'],validate='one_to_one')
        assert len(joined)==(180 if b=='imagenet50' else 200)
        np.testing.assert_allclose(joined.one_nn,joined.cold_source,atol=1e-6)
    print('Verified incoming weights, independent dense replay, 25 smaller pools and full-pool scores.')

if __name__=='__main__':test()
