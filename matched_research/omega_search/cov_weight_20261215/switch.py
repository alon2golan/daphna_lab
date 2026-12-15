"""Exact incremental change in predicted 1NN correctness for every pending query."""
import numpy as np

from pilot import unit

METHODS=('pc_switch_raw','pc_switch_cover','pc_switch_local','pc_switch_local_cover')


def predictions(z,near,labeled,y):
    labels, idx=np.unique(y,return_inverse=True)
    centers=np.zeros((len(labels),z.shape[1]),dtype=z.dtype)
    np.add.at(centers,idx,z[labeled])
    pred=(z@unit(centers).T).argmax(1)
    counts=np.zeros((len(z),len(labels)),np.int16)
    np.add.at(counts,(np.arange(len(z))[:,None],pred[near]),1)
    return pred,counts,idx


def choose(g,sim,cutoff,previous,owner,pred,votes,bonus,count=100,trace=None):
    # Row j lists candidates i able to influence target j. Reverse incidence
    # from a candidate i is the same CSR row because the ball graph is symmetric.
    n=len(pred)
    current=cutoff.copy()
    curr=votes[np.arange(n),owner].copy()
    curr[~np.isfinite(current)]-=bonus
    source=g.indices
    degree=np.diff(g.indptr)
    targets=np.repeat(np.arange(n,dtype=np.int32),degree)
    support=votes[targets,pred[source]]
    vals=np.where(sim>current[targets],support-curr[targets],0)
    gains=np.bincount(source,weights=vals,minlength=n).astype(np.int64)
    blocked=np.zeros(n,bool)
    blocked[previous]=True
    picks=[]
    for _ in range(count):
        gains[blocked]=np.iinfo(np.int64).min
        if trace is not None:
            trace.append(gains.copy())
        i=int(gains.argmax())
        blocked[i]=True
        picks.append(i)
        row=slice(*g.indptr[i:i+2])
        changed=sim[row]>current[source[row]]
        j=source[row][changed]
        if not len(j):
            continue
        current[j]=sim[row][changed]
        curr[j]=votes[j,pred[i]]
        # Concatenate exactly the rows belonging to targets that changed owner.
        length=degree[j]
        ends=length.cumsum()
        pos=np.arange(ends[-1])+np.repeat(g.indptr[j]+length-ends,length)
        t=targets[pos]
        new=np.where(sim[pos]>current[t],support[pos]-curr[t],0)
        np.add.at(gains,source[pos],new-vals[pos])
        vals[pos]=new
    return np.array(picks)


def order(name,x,z,near,g,sim,y,first,limit=2000):
    import closer
    assert name in METHODS
    chosen=first.copy()
    score=np.full(len(x),-np.inf)
    current=np.zeros(len(x),int)
    cutoff=np.full(len(x),-np.inf,dtype=sim.dtype)
    for step in range(len(first),limit,100):
        last=chosen[-100:]
        closer.update(g,sim,cutoff,last)
        sims=x@x[last].T
        best=sims.argmax(1)
        q=sims[np.arange(len(x)),best]
        current=np.where(q>score,step-100+best,current)
        score=np.maximum(score,q)
        pred,votes,idx=predictions(z,near,chosen,y[chosen])
        bonus=near.shape[1] if name.endswith('_cover') else 0
        batch=choose(g,sim,cutoff,chosen,idx[current],pred,votes,bonus)
        chosen=np.r_[chosen,batch]
    assert len(chosen)==len(np.unique(chosen))==limit
    return chosen
