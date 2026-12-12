"""Value of a neighboring label under maximal agreement of its class probabilities."""
import numpy as np


def weights(probabilities, neighbors, rule="transfer"):
    p = np.asarray(probabilities)
    neighbors = np.asarray(neighbors)
    if p.ndim != 2 or not np.isfinite(p).all() or np.min(p) < 0:
        raise ValueError("Invalid matrix of class probabilities")
    np.testing.assert_allclose(p.sum(1),1,atol=1e-5,rtol=0)
    if neighbors.ndim != 2 or len(neighbors) != len(p) or neighbors.shape[1] < 1:
        raise ValueError("Every training image needs a neighborhood")
    error = np.maximum(1-p.max(axis=1),0)
    if rule=="point":
        return error.astype(float)
    if rule=="neighbor":
        return error[neighbors].mean(1,dtype=float)
    if rule!="transfer":
        raise ValueError(rule)
    out = np.empty(len(p))
    for start in range(0,len(p),256):
        ids=neighbors[start:start+256]
        total_variation=.5*np.abs(p[ids]-p[start:start+len(ids),None,:]).sum(2,dtype=float)
        out[start:start+len(ids)]=np.maximum(error[ids]-total_variation,0).mean(1)
    return out


def check():
    p=np.array([[.6,.4],[.5,.5],[.1,.9]])
    links=np.array([[1,2],[0,2],[0,1]])
    np.testing.assert_allclose(weights(p,links)[0],.2)
    rng=np.random.default_rng(20)
    p=rng.dirichlet(np.ones(5),size=18)
    near=np.argsort(rng.random((18,18))+2*np.eye(18),axis=1)[:,:4]
    exact=np.empty(len(p))
    for j in range(len(p)):
        gains=[]
        for t in near[j]:
            overlap=np.minimum(p[j],p[t])
            a=p[j]-overlap
            b=p[t]-overlap
            joint=np.diag(overlap)
            if a.sum()>1e-15:
                joint+=np.outer(a,b)/a.sum()
            np.testing.assert_allclose(joint.sum(0),p[t],atol=1e-14)
            np.testing.assert_allclose(joint.sum(1),p[j],atol=1e-14)
            gains.append(max(0,joint.trace()-p[t].max()))
        exact[j]=np.mean(gains)
    np.testing.assert_allclose(weights(p,near),exact,atol=1e-14,rtol=0)
    assert (weights(p,near)<=weights(p,near,"neighbor")+1e-12).all()
    constant=np.tile(p[0],(len(p),1))
    np.testing.assert_allclose(weights(constant,near),weights(constant,near,"point"))
    np.testing.assert_allclose(weights(np.eye(len(p)),near),0)


if __name__=="__main__":
    check()
