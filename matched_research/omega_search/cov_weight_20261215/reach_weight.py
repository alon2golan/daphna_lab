"""Discount covered regions by changing only the target weight in the original two selectors."""
import json
import sys
import numpy as np
from links import inputs,evaluate
from fermat import lengths,paths,pick
from spread import RADII,HERE
from shortfall import pc
import max_weight
from pilot import ABL

class Discount:
    def __init__(self,graph,first,kind):
        self.graph=graph
        self.kind=kind
        self.n=np.zeros(graph.shape[0],np.int32)
        self.omega=np.ones(len(self.n))
        for i in first:self.update(i)

    def update(self,i):
        g=self.graph
        j=g.indices[slice(*g.indptr[i:i+2])]
        self.n[j]+=1
        if self.kind=='count':self.omega[j]=1/(1.+self.n[j])
        elif self.kind=='once':self.omega[j]=.5
        else:assert self.kind=='unit'
        return self.omega


def run(bank):
    meta=inputs(bank)
    x,g=meta[0],meta[5]
    expanded=paths(g,lengths(x,g,RADII[bank])**5)
    np.testing.assert_array_equal(pick(expanded,True),np.load(HERE/f'fermat_{bank}.npz')['fermat5_self'])
    parent={'pc':np.load(HERE/f'spread_{bank}.npz')['plain'],
            'mh':np.load(ABL/f'long_grid/orders/{bank}/maxherding.npz')['ids'][:2000]}
    cache=max_weight.CACHE/bank
    assert json.loads((cache/'cache.json').read_text())['rbf_sha256']==max_weight.HASHES[bank]
    np.testing.assert_array_equal(np.load(cache/'first.npy'),parent['mh'][:100])
    orders={}
    for name,base in parent.items():
        first=base[:100]
        for kind in ('unit','count','once'):
            w=Discount(expanded,first,kind)
            if name=='pc':
                ids=pc(g,w,first,2000)
            else:
                engine=max_weight.Continuation(cache)
                batch,rewards=engine.query(w.omega,batch=1900,decreasing_weights_after_pick=w.update)
                assert rewards.min()>0
                ids=np.r_[first,batch]
            np.testing.assert_array_equal(ids[:100],first)
            if kind=='unit':np.testing.assert_array_equal(ids,base)
            else:orders[f'{name}_reach_{kind}']=ids
            print(bank,name,kind,'verified',flush=True)
    evaluate(bank,meta,'reach_weight',orders)

if __name__=='__main__':
    for b in sys.argv[1:]:run(b)
