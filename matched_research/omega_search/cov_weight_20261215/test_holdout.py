"""Compare the one-class correction with rebuilding every prototype."""
import numpy as np
from pilot import unit,weight
from holdout import predict


def test():
    for seed in range(6):
        rng=np.random.default_rng(seed)
        z=unit(rng.normal(size=(142,40)))
        near=np.argsort(-z@z.T)[:,1:14]
        labeled=rng.permutation(len(z))[:21]
        y=np.r_[rng.integers(4,size=19),5,12]
        labels,owner=np.unique(y,return_inverse=True)
        idx=(z@z[labeled].T).argmax(1)
        sums=np.zeros((len(labels),z.shape[1]))
        np.add.at(sums,owner,z[labeled])
        expected=[]
        for k,j in enumerate(idx):
            mask=np.arange(len(y))!=j
            choices=np.unique(owner[mask])
            centers=unit(np.stack([np.sum(z[labeled[mask&(owner==v)]],axis=0) for v in choices]))
            expected.append(choices[(centers@z[k]).argmax()])
        np.testing.assert_array_equal(predict(z,labeled,owner,idx,sums,z@unit(sums).T),expected)
        votes=weight('pc_every_holdout',z,near,None,None,idx,labeled,y)
        np.testing.assert_array_equal(votes,(np.array(expected)[near]!=owner[idx,None]).sum(axis=1))
    print('Matched full exclusion and refitting on each of 852 peer predictions.')


if __name__=='__main__':test()
