"""Uniform fixed radii in place of the single indicator. No additional label information."""
import sys
import numpy as np
from grid_validation import build,radii,graph
from links import inputs,evaluate,fraction
from size_study import support,transition
from coherence import agree,integer
from spread import RADII,HERE


def mean_ball(edge,indices,anchor,original):
    g=edge.astype(np.float32)
    m=len(indices)
    counts=np.zeros(8,dtype=np.int16)
    for k in indices:counts[1:k+1]+=1
    g.data=counts[edge.data].astype(np.float32)
    g.eliminate_zeros()
    if anchor in indices:
        g=g+original.astype(np.float32)-graph(edge,anchor).astype(np.float32)
    g.eliminate_zeros()
    g.sort_indices()
    assert g.has_canonical_format and g.data.min()>0 and g.data.max()<=m
    return g


def run(b):
    meta=inputs(b)
    x,original,near,z=meta[0],meta[5],meta[7],meta[8]
    grid=list(radii(b))
    h=[transition(support(near,m)) for m in (False,True)]
    edge=build(x,grid)
    anchor=grid.index(round(1000*RADII.get(b,.65)))+1
    assert (graph(edge,anchor)!=original).nnz<=10
    out={}
    for subset in [list(range(1,8)),[3,4,5]]:
        g=mean_ball(edge,subset,anchor,original)
        m=len(subset)
        g.data/=m
        a=agree(g,z)
        for i,name in enumerate(('plain','directed','mutual')):
            # Keep exact integer frequencies for the binary-ball average.
            if i==0:
                kernel=g.copy()
                kernel.data=np.rint(g.data*m).astype(np.int32)
            else:
                kernel=integer(a@h[i-1])
            out[f'ball{m}_{name}']=fraction.lazy(kernel,np.array([],int),2000)
            print(b,name,m,kernel.nnz,flush=True)
            del kernel
    evaluate(b,meta,'average',out)
if __name__=='__main__':
    for b in sys.argv[1:]:run(b)
