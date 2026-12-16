"""Check the algebra and all locked selection histories."""
import numpy as np
import pandas as pd
from overlap_parts import part,history,HERE,ALL,RULES,orders

def check():
    a=np.linspace(-1,1,5001)
    p=np.maximum(a,0)**2
    v=part('variance')(a)
    q=part('squared')(a)
    np.testing.assert_allclose(p,v+q,atol=1e-12)
    assert np.min(v)>=0 and np.max(v)<=.25 and np.min(q)>=0 and np.max(q)==1
    t=pd.read_csv(HERE/'overlap_parts_trials.csv')
    assert len(t)==2940
    assert t[t.condition.eq('cifar100n')].annotation_sha256.eq(
        'fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319').all()
    for b in ALL:
        parent=orders(b)['positive']
        for m in RULES:
            a=history(b,m)
            assert len(a)==len(np.unique(a))==2000 and a[0]==parent[0]
            g=t[t.bank.eq(b)&t.method.eq(m)]
            assert len(g)==(180 if b=='imagenet50' else 200)
            for n in range(100,2001,100):
                assert g[g.budget.eq(n)].changed.eq(len(np.setdiff1d(a[:n],parent[:n]))).all()
    print('Overlap identity, locked histories and five banks passed')

if __name__=='__main__':
    check()
