import numpy as np
from scipy.stats import rankdata


def boundary_distances(features, prototypes):
    if len(prototypes) < 2:
        return np.ones(len(features))
    norms=np.linalg.norm(prototypes[:,None,:]-prototypes[None,:,:],axis=2)
    distances=np.empty(len(features))
    for start in range(0,len(features),512):
        scores=features[start:start+512] @ prototypes.T
        winner=scores.argmax(axis=1)
        own=scores[np.arange(len(scores)),winner]
        denom=norms[winner]
        # Coincident prototypes give identical predictions everywhere. Ignore their empty boundary.
        gaps=np.divide(own[:,None]-scores,denom,out=np.full(scores.shape,np.inf),where=denom>1e-12)
        distances[start:start+len(scores)]=gaps.min(axis=1)
    return distances


def target_weights(features,selected,observed):
    _,code=np.unique(observed,return_inverse=True)
    sums=np.zeros((code.max()+1,features.shape[1]),dtype=np.float64)
    np.add.at(sums,code,features[selected])
    lengths=np.linalg.norm(sums,axis=1)
    keep=lengths>1e-12
    prototypes=sums[keep]/lengths[keep,None]
    d=boundary_distances(features,prototypes)
    return (len(d)+.5-rankdata(d,method="average"))/len(d)
