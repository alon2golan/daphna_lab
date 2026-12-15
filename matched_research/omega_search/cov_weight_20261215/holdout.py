"""Remove each peer's own nearest representative from its class score."""
import numpy as np


def predict(z,selected,owner,idx,sums,scores):
    if len(selected)==1:
        return scores.argmax(axis=1)
    # One leave-one-out prototype per labeled image. This is independent
    # of which peer looks up that image, so avoid a pool-size-by-feature copy.
    remaining=sums[owner]-z[selected]
    norms=np.linalg.norm(remaining,axis=1)
    remaining/=np.maximum(norms[:,None],1e-20)
    empty=np.bincount(owner)[owner]==1
    data=scores.copy()
    for i in range(0,len(z),1024):
        rows=np.arange(i,min(i+1024,len(z)))
        ids=idx[rows]
        val=np.einsum('ij,ij->i',z[rows],remaining[ids])
        val[empty[ids]]=-np.inf
        data[rows,owner[ids]]=val
    return data.argmax(1)
