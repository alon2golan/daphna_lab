import numpy as np
from boundary import weight


def test():
    rng=np.random.default_rng(245)
    x=rng.normal(size=(230,21)).astype(np.float32)
    x/=np.linalg.norm(x,axis=1,keepdims=True)
    neighbors=np.argsort(-x@x.T)[:,1:14]
    chosen=rng.choice(len(x),48,replace=False)
    known=rng.integers(9,size=48)
    current=(x@x[chosen].T).argmax(1)
    def actual(rule):
        return weight(rule,x,neighbors,current,known,chosen,.65)
    changes=np.array([sum(known[current[i]]!=known[current[j]] for j in group) for i,group in enumerate(neighbors)])
    np.testing.assert_array_equal(actual('change'),changes)
    np.testing.assert_array_equal(actual('base'),changes+13)
    np.testing.assert_array_equal(actual('index'),(current[neighbors]!=current[:,None]).sum(1))
    raw=np.square((x-x[chosen[current]]).astype(float)).sum(1)
    np.testing.assert_allclose(actual('distance')/1e6,raw,atol=5.01e-7)
    np.testing.assert_allclose(actual('excess')/1e6,np.maximum(raw-.65**2,0),atol=5.01e-7)
    print('Matched direct label and index disagreements and distance formulas.')


if __name__=='__main__':test()
