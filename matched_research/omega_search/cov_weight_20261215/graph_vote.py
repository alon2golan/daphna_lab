"""Two-by-two ablation of the class vote used only for acquisition."""
import sys
import numpy as np
from represented import run,pilot

METHODS=['raw_sum','graph_unit','graph_sum']

def score_factory(z):
    def weight(name,x,near,g,covered,current,ids,observed):
        if not len(ids):return np.ones(len(x),np.int64)
        key=name[3:]
        assert key in [*METHODS,'raw_unit']
        h=z if key.startswith('graph_') else x
        _,owner=np.unique(observed,return_inverse=True)
        centers=np.zeros((owner.max()+1,h.shape[1]),dtype=h.dtype)
        np.add.at(centers,owner,h[ids])
        if key.endswith('unit'):
            centers=pilot.unit(centers)
        vote=(h@centers.T).argmax(1)
        return (vote[near]!=owner[current,None]).sum(axis=1)
    return weight

if __name__=='__main__':
    for bank in sys.argv[1:]:run(bank,'graph_vote',METHODS,score_factory)
