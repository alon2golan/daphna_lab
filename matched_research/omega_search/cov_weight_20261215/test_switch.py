import numpy as np
from scipy.sparse import csr_matrix
from switch import choose


def test():
    rnd=np.random.default_rng(2359)
    for n in (32,64,150):
        for trial in range(8):
            a=rnd.integers(6,size=(n,n))
            s=a+a.T
            np.fill_diagonal(s,15)
            ball=s>=8
            g=csr_matrix(ball)
            initial=rnd.choice(n,8,replace=False)
            labels=rnd.integers(5,size=len(initial))
            pred=rnd.integers(5,size=n)
            counts=rnd.multinomial(13,[.2]*5,size=n)
            old=s[initial].argmax(0)
            cutoff=s[initial].max(0).astype(float)
            cutoff[cutoff<8]=-np.inf
            for bonus in [0,13]:
                trace=[]
                selected=choose(g,s[ball],cutoff,initial,labels[old],pred,counts,bonus,16,trace)
                def objective(picks):
                    centers=np.r_[initial,np.array(picks,dtype=int)]
                    m=np.vstack([s[initial],np.where(ball[picks],s[picks],-1)])
                    answer=np.r_[labels,pred[picks]][m.argmax(0)]
                    return int(counts[np.arange(n),answer].sum()+bonus*ball[centers].any(0).sum())
                ordered=[]
                for step,i in enumerate(selected):
                    base=objective(ordered)
                    dense=np.array([objective(ordered+[u])-base for u in range(n)])
                    dense[[*initial,*ordered]]=np.iinfo(np.int64).min
                    np.testing.assert_array_equal(dense,trace[step])
                    assert i==dense.argmax()
                    ordered.append(i)
    print('Every signed candidate gain matched direct objective recomputation.')


if __name__=='__main__':test()
