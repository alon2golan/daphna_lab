"""Path ball degree ratios as a target prior. The actual acquisition kernels stay fixed."""
import sys
import numpy as np
from fermat import lengths, paths, pick, RADII
from peer_diversity import ALL, HERE, inputs, geometry
from noise_transfer import FIXED


def build(b):
    x,_,_,_,y,ball,_,_,_,_=inputs(b)
    assert b in ALL and (b=='imagenet50' or 'cifar100n' in y)
    r=FIXED[b]/1000
    g,_,base=geometry(b,x,ball)
    np.testing.assert_array_equal(pick(g,True),base)
    path=paths(g,lengths(x,g,r)**3)
    d,t=np.diff(g.indptr),np.diff(path.indptr)
    assert (t>=d).all() and d.min()>0
    seq=pick(path,True)
    no_self=pick(path,False)
    if r==RADII.get(b,.65):
        original=np.load(HERE/f'fermat_{b}.npz')
        np.testing.assert_array_equal(original['fermat3_self'],seq)
        np.testing.assert_array_equal(original['fermat3'],no_self)
    assert len(seq)==len(no_self)==2000
    print(b,r,g.nnz,path.nnz,'changed degrees',np.mean(d!=t),'ratio',np.quantile(t/d,[0,.5,.9,.99,1]))
    out=HERE/f'path_reach_{b}.npz'
    records=dict(radius=np.array(r), degree=d, reach=t, path_self=seq, path_open=no_self)
    if out.exists():
        for k,a in records.items():np.testing.assert_array_equal(a,np.load(out)[k])
    else:np.savez_compressed(out,**records)


if __name__=='__main__':build(sys.argv[1])
