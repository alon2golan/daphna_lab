"""Fixed historical-radius check. Reuse identical snapshots when radii agree."""
import sys
import numpy as np
from direction import HERE,FIXED,PARENTS,inputs,kernels,weighted,evaluate,lazy,pilot

RADII={**FIXED,'imagenet50':850,'moco':650}
OLD={'directed':'cold_source','pc':'plain'}
METHODS={'directed_ridge':'directed','directed_scalar':'directed'}

def run(b):
    assert RADII[b]!=FIXED[b]
    x,test,truth,eligible,y,g,_,near,z,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    archive=np.load(HERE/f'scale_{b}.npz')
    paths={m:archive[f'{k}_{RADII[b]}'] for m,k in OLD.items()}
    np.testing.assert_array_equal(paths['pc'],pilot.pick(g,np.zeros(len(x),bool),np.ones(len(x),np.int64),2000))
    name,k=next(kernels(g,near,z))
    np.testing.assert_array_equal(paths['directed'],lazy(k,np.array([],int),2000))
    for m in METHODS:
        paths[m]=weighted(k,z,m.split('_')[1],paths[name][:100])
        print(b,m,'historical radius acquired',flush=True)
    evaluate('direction_anchor',b,paths,METHODS,x,test,truth,eligible,y,ann,radii=RADII)

if __name__=='__main__':
    for b in sys.argv[1:]:run(b)
