"""The total batch gain equals the fraction of the initial residual closed."""
import numpy as np
from relative_gain import weights
from closer_gap import rescale

d=np.array([0,4,6,2])
gap=np.array([0,.5,.25,.8])
np.testing.assert_array_equal(rescale(d,gap,'pc_gap_divide'),[0,800000,2400000,250000])
np.testing.assert_array_equal(rescale(d,gap,'pc_gap_multiply'),[0,200000,150000,160000])

rng=np.random.default_rng(17)
for _ in range(200):
    x=rng.normal(size=(25,5))
    x=x/np.linalg.norm(x,axis=1,keepdims=True)
    kernel=np.exp(-np.sum((x[:,None]-x[None,:])**2,axis=2))
    initial=kernel[:4].max(axis=0)
    votes=rng.integers(0,14,len(x))
    w=weights(votes,initial)
    assert np.isfinite(w).all() and np.all(w[:4]==0)
    total=np.zeros(len(x))
    current=initial.copy()
    for i in rng.permutation(len(x))[:10]:
        total+=w*np.maximum(kernel[i]-current,0)
        current=np.maximum(kernel[i],current)
    expected=np.zeros(len(x))
    expected[4:]=votes[4:]*(current[4:]-initial[4:])/(1-initial[4:])
    np.testing.assert_allclose(total,expected,atol=1e-12)
    assert np.all(total<=votes+1e-10)
print('Relative target-weight identity and upper bound verified in 200 random batches.')
