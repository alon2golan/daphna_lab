"""Compare the sparse updates with independent dense greedy examples."""
import numpy as np
from scipy.sparse import csr_matrix
import closer
import revisit
import visit_limit
import center_guard
from angular import kernel, collision, winner, orders
from immediate import immediate
from guard_score import conflicts


def dense(a,w,idx,group,old,inside,guard,kind,n):
    claimed=np.zeros(len(w),bool)
    claimed[old]=True
    out=[]
    buckets=group.copy()
    if kind=='inside':
        buckets[~inside]=len(old)
    if kind not in ('territory','inside'):
        buckets[:]=len(old)
    one_hot=np.eye(len(old)+1,dtype=int)[buckets]
    budget=((a*(w*(~claimed)))@one_hot).max(axis=0)
    budget[-1]=w.sum()
    forbidden=inside.copy() if guard else np.zeros(len(w),bool)
    forbidden[old]=True
    weights=w.copy()
    for _ in range(n):
        mass=(a*(weights*(~claimed)))@one_hot
        gain=np.minimum(budget,mass).sum(1)
        gain[forbidden]=-1
        if gain.max()==0:
            gain=(a&~claimed).sum(1)
            gain[forbidden]=-1
            weights[:]=1
            one_hot[:]=0
            one_hot[:,-1]=1
            budget[-1]=len(w)
            mass=(a*(weights*(~claimed)))@one_hot
        j=gain.argmax()
        assert gain[j]>0
        out.append(j)
        claimed|=a[j]
        budget-=np.minimum(budget,mass[j])
        forbidden[j]=True
        if guard=='separated':
            forbidden|=idx[j]
    return out


def check():
    n=np.arange(4)
    a=np.array([12,10,8,6])
    for m,expected in [('risk',a*.25**n),('half',a*.5**n),('free',a*.25**np.maximum(n-1,0)),('count',13*.25**n)]:
        np.testing.assert_array_equal(revisit.discount(m,n,a,.25),np.rint(expected*100000))
    for seed in range(15):
        rng=np.random.default_rng(seed)
        x=rng.normal(size=(48,10))
        x/=np.linalg.norm(x,axis=1)[:,None]
        sim=x@x.T
        graph=sim>.52
        g=csr_matrix(graph)
        edges=sim[graph]
        old=np.array([5,12,18,30])
        group=sim[:,old].argmax(1)
        threshold=np.full(len(x),-np.inf)
        closer.update(g,edges,threshold,old)
        a=graph&(sim>threshold)
        w=rng.integers(0,14,len(x)) if seed else np.zeros(len(x),int)
        for guard in [None,'outside','separated']:
            expected=dense(a,w,graph,group,old,np.isfinite(threshold),guard,None,7)
            np.testing.assert_array_equal(closer.choose(g,edges,threshold,old,w,7,guard),expected)
        for m in ['inside','territory','uncapped']:
            expected=dense(a,w,graph,group,old,np.isfinite(threshold),None,m,7)
            np.testing.assert_array_equal(visit_limit.choose(g,edges,threshold,old,w,group,m,7),expected)
            np.testing.assert_array_equal(g.toarray(),graph)
        assert conflicts(g,old,group)==np.mean(np.any(graph[old][:,old]&(group[old,None]!=group[None,old]),axis=1))
        k=csr_matrix(graph.astype(int))
        for m in ['angular','excess','positive','twoview']:
            f=kernel(m,10)
            ids=immediate(k,x,limit=7,features=x if m=='twoview' else None,similarity=f)
            b=np.zeros(len(x),int)
            mass=np.zeros(len(x))
            for t,i in enumerate(ids):
                score=np.maximum(0,k.toarray()-b)@np.rint(100000/(1+mass))
                score[ids[:t]]=-1
                assert score.argmax()==i
                mass+=f(sim[i],(x.astype('f')@x[i].astype('f')).astype(float))
                b=np.maximum(b,graph[i])
    np.testing.assert_allclose(collision(np.array([-1,0,1]),7),[0,1/128,1])
    assert abs(kernel('excess',100)(np.array([0]))[0])<1e-12
    assert winner()=='angular' and center_guard.best()=='separated' and revisit.shortlist()=='half'
    for bank in revisit.BANKS:
        assert len(orders(bank))==4
    print('Sparse and dense voting, angle probabilities, eligibility and fixed validation choices passed')


if __name__=='__main__':
    check()
