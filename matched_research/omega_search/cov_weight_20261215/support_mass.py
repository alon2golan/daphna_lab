"""Target votes discounted by the support for that direction in the labeled pool."""
import sys
import numpy as np
import pandas as pd
from noise_transfer import FIXED, HERE, inputs, geometry, pilot, score

METHODS=['mass_disagreement','coverage_first','mass_first','mass_plain','priority']
def support(z,ids):
    # Avoid any N by N matrix. For a fixed batch threshold use the same kernel for all targets.
    t=z[ids]
    return np.maximum(0,np.einsum('ij,ij->i',z@(t.T@t),z,optimize=False))

def weight_fn(z):
    def weight(name,x,near,g,covered,current,ids,observed):
        key=name[3:]
        if len(ids)==0:return np.ones(len(x),np.int64)
        if key!='mass_plain':
            v=pilot.weight('pc_every_vote',x,near,g,covered,current,ids,observed)
        if key=='priority':return (13*len(x)+1)*(~covered)+v
        if key=='mass_plain':v=np.ones(len(z))
        if key in ('coverage_first','mass_first'):v=np.where(covered,v,13)
        if key=='coverage_first':return v
        assert key in ('mass_disagreement','mass_first','mass_plain')
        return np.rint(100000*v/(1+support(z,ids))).astype(np.int64)
    return weight

def measure(b,c,method,r,ids,parent,eligible,v,annotations,x,test,truth):
    sums=np.zeros((50 if b=='imagenet50' else 100,x.shape[1]),dtype=x.dtype)
    for row in score(b,c,method,r,ids,parent,eligible,v,annotations,x,test,truth):
        n=row['budget']
        step=ids[n-100:n]
        np.add.at(sums,v[step],x[step])
        pred=test@pilot.unit(sums).T
        pred[:,np.linalg.norm(sums,axis=1)==0]=-np.inf
        row['prototype']=100*np.mean(pred.argmax(axis=1)==truth)
        yield row

def run(b):
    x,test,truth,eligible,y,frozen,_,near,z,annotations=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    g,sim,parent=geometry(b,x,frozen)
    np.testing.assert_allclose(support(z,parent[:100]),((z@z[parent[:100]].T)**2).sum(1),atol=1e-4)
    old=np.load(HERE/f'noise_fixed_{b}.npz')
    paths={}
    rows=[]
    mass=weight_fn(z)
    independent=pilot.order('pc_mass_plain',x,x,near,g,np.zeros(len(x),int),parent,score=mass)
    for c,v in y.items():
        for m in ['fine_pc','disagreement',*METHODS]:
            if m=='fine_pc':ids=parent
            elif m=='disagreement':ids=old[c+'_disagreement']
            elif m=='mass_plain':ids=independent
            else:ids=pilot.order('pc_closer_'+m,x,x,near,g,v,parent,sim,score=mass)
            paths[c+'_'+m]=ids
            rows.extend(measure(b,c,m,FIXED[b],ids,parent,eligible,v,annotations,x,test,truth))
        print(b,c,len(rows),'checked',flush=True)
    pd.DataFrame(rows).to_csv(HERE/f'support_mass_{b}.csv',index=False,float_format='%.7f')
    np.savez_compressed(HERE/f'support_mass_{b}.npz',**paths)

if __name__=='__main__':
    for b in sys.argv[1:]:run(b)
