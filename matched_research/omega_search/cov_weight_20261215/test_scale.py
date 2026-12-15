"""Independent probability, graph, score and order checks for radius and support ablations."""
import math
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from competition import weights
from averaged import mean_ball
from grid_validation import build,graph
from exclude import without_diagonal
from size_study import support,transition
from peer_grid import HERE,BANKS,IDX,baseline


def test():
    rng=np.random.default_rng(51)
    d=np.arange(1,20)
    for m in (0,1,3,19):
        p=d/19
        expected=sum(math.comb(m,k)*p**k*(1-p)**(m-k)/(1+k) for k in range(m+1))
        np.testing.assert_allclose(weights(d,19,m,'share'),expected,atol=1e-10)
        np.testing.assert_allclose(weights(d,19,m,'miss')+weights(d,19,m,'hit'),1.)
    x=rng.normal(size=(93,4)).astype(np.float32)
    x/=np.linalg.norm(x,axis=1,keepdims=True)
    d=np.linalg.norm(x[:,None]-x[None],axis=2)
    r=range(550,701,25)
    codes=build(x,r)
    for i,rr in enumerate(r,1):
        np.testing.assert_array_equal(graph(codes,i).toarray(),d<rr/1000)
    base=graph(codes,4)
    for group in ((3,4,5),tuple(range(1,8))):
        expected=sum((d<r[i-1]/1000).astype(int) for i in group)
        v=mean_ball(codes,group,4,base)
        np.testing.assert_array_equal(v.toarray(),expected)
        for k in range(1,14):
            sel=rng.choice(len(d),k,False)
            gain=sum(np.count_nonzero((d<r[i-1]/1000)&(d[sel].min(0)>=r[i-1]/1000),axis=1) for i in group)
            np.testing.assert_array_equal(np.maximum(0,expected-expected[sel].max(0)).sum(1),gain)
    for n in (0,3,13,39):
        neigh=np.argsort(d)[:,1:n+1]
        h=np.eye(len(d))
        h[np.arange(len(d))[:,None],neigh]=1.
        for mutual in (True,False):
            t=h*h.T if mutual else h
            s=transition(support(neigh,mutual)).toarray()
            np.testing.assert_allclose(s,t.T/t.sum(0)[:,None],atol=1e-6)
            assert np.allclose(s.sum(1),1)
            transformed=without_diagonal(csr_matrix(s))
            np.testing.assert_allclose(transformed.toarray(),s-np.diag(np.diag(s)))
    q=baseline().merge(pd.read_csv(HERE/'peer_grid.csv'),on=IDX,validate='one_to_one')
    scores=pd.read_csv(HERE/'peer_scores.csv').query('reference=="best3"')
    for (b,c),t in q[q.budget.le(1400)].groupby(['bank','condition']):
        high=t[['maxherding','uherding','probcover','plain','fine_pc']].max(axis=1)
        for row in scores[scores.bank.eq(b)&scores.condition.eq(c)].itertuples():
            gap=t[row.method].sub(high).round(6)
            assert row.wins==gap.gt(0).sum() and row.ties==gap.eq(0).sum()
            assert abs(gap.mean()-row.mean_pp)<1e-6
    print('Verified random-share formula, averaged ball gains, peer updates and strengthened scorecards.')
if __name__=='__main__':test()
