"""A single diagonal change before or after sharing the coverage credit."""
import sys
import numpy as np
from links import inputs,evaluate,HERE,fraction
from size_study import support,transition
from coherence import agree,integer
from fermat import pick


def without_diagonal(matrix):
    m=matrix.copy().tocsr()
    m.setdiag(0)
    m.eliminate_zeros()
    m.sort_indices()
    return m


def variants(g,near,z):
    a=agree(g,z)
    yield 'pc_noself',without_diagonal(g.astype(np.int32))
    for label,mutual in [('directed',False),('mutual',True)]:
        p=transition(support(near,mutual))
        kernel=integer(a@p)
        yield label+'_self',kernel
        yield label+'_no_target',without_diagonal(kernel)
        del kernel
        yield label+'_no_vote',integer(without_diagonal(a)@p)


def run(b):
    meta=inputs(b)
    g,prior,near,z=meta[5:9]
    out={}
    for name,k in variants(g,near,z):
        ids=fraction.lazy(k,np.array([],int),2000)
        if name=='directed_self':
            np.testing.assert_array_equal(ids,prior['cold_source'])
        elif name=='mutual_self':
            np.testing.assert_array_equal(ids,np.load(HERE/f'links_{b}.npz')['mutual_source'])
        else:
            if name=='pc_noself':np.testing.assert_array_equal(ids,pick(g,False))
            out[name]=ids
        print(b,name,'done',flush=True)
    evaluate(b,meta,'exclude',out)

if __name__=='__main__':
    for b in sys.argv[1:]:run(b)
