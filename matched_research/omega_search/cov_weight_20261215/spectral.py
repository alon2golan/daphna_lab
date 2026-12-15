"""Estimate 1NN agreement changes with unlabeled graph coordinates."""
import numpy as np
import pandas as pd
import sys
import pilot
from nearest import CACHE,cache,greedy
from spread import bank_graph,RADII,HERE
NAMES=['agreement','no_self','coverage','inside']

def run(bank):
    raw,near,g,eligible,labels,test,truth=pilot.validated(bank)
    meta=pilot.metadata(bank)
    b=np.load(CACHE/f'basis_{bank}.npz')
    assert b['feature'].item()==meta['feature_sha256']
    z=b['z']
    np.testing.assert_allclose(np.linalg.norm(z,axis=1),1.,atol=1e-5)
    x=pilot.unit(raw)
    query=pilot.unit(test)
    g=bank_graph(bank,g)
    parent=np.load(HERE/f'spread_{bank}.npz')['plain']
    edges=cache(bank,x,parent[:100])
    histories={'eigenvalues':b['vals'],'residual':b['residual']}
    rows=[]
    for mode,m in enumerate(NAMES,1):
        ids,gains,_=greedy(g,edges,parent[:100],2000,False,z,mode)
        histories[m]=ids
        histories[m+'_gain']=gains
        sim=query@x[ids].T
        for budget in range(100,2001,100):
            sel=ids[:budget]
            pos=sel[sim[:,:budget].argmax(1)]
            for c,y in labels.items():
                rows.append(dict(bank=bank,condition=c,budget=budget,seed=0,method='graph_'+m,radius=RADII[bank],
                                annotation_sha256=meta['annotations'][c][1],membership_key=pilot.membership(eligible[sel],y[sel]),
                                one_nn=100*np.mean(y[pos]==truth)))
        print(bank,m,'nonpositive',np.sum(gains<=0),flush=True)
    np.savez_compressed(HERE/f'spectral_{bank}.npz',**histories)
    pd.DataFrame(rows).to_csv(HERE/f'spectral_{bank}.csv',index=False,float_format='%.7f')
if __name__=='__main__':
    for bank in sys.argv[1:]:run(bank)
