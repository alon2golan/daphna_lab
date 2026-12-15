from itertools import product
import numpy as np
from agreement import score


def test():
    # Enumerate every ordered draw pair, with and without replacement.
    rng=np.random.default_rng(614)
    for k in (2,5,13):
        counts=rng.integers(7,size=(64,k))
        owners=rng.integers(7,size=64)
        ref=[[],[],[]]
        for row,a in zip(counts,owners,strict=True):
            same=sum(int(x==a) for x in row)
            vals=[int(row[i]==row[j])-int(row[i]==a) for i,j in product(range(k),repeat=2)]
            distinct=[int(row[i]==row[j])-int(row[i]==a) for i,j in product(range(k),repeat=2) if i!=j]
            ref[0].append(max(0,sum(vals)))
            ref[1].append(max(0,sum(distinct)))
            ref[2].append(np.bincount(row).max()-same)
        for kind,actual in zip(('expected','distinct','mode'),ref,strict=True):
            np.testing.assert_array_equal(score('pc_every_'+kind,counts,owners,7),actual)
    print('Agreement gains match full pair enumeration.')


if __name__=='__main__':test()
