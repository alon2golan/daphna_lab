"""Re-use the frozen three-ball kernel and change only its target discount."""
import hashlib
import sys
import numpy as np
import pandas as pd
from direction import mass, kernels, weighted, inputs, HERE, FIXED
from radius_mixture import radii,build,mean_ball,RADII,sha,RULES

TESTS=['half','double','close']
def demand(z,ids,rule):
    if rule=='close':
        m=np.zeros(len(z))
        for k in range(0,len(ids),100):
            v=z@z[ids[k:k+100]].T
            np.maximum(v,0.,out=v)
            np.square(v,out=v)
            m+=np.einsum('ij,ij->i',v,v)
        return 1/(1+m)
    return (1+mass(z,ids))**{'half':-.5,'double':-2.}[rule]

def generate(b):
    x,_,_,_,y,frozen,_,near,z,_=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    original=np.load(HERE/f'mix_orders_{b}.npz')
    grid=list(radii(b))
    ball=mean_ball(build(x,grid),[3,4,5],grid.index(RADII[b])+1,frozen)
    ball.data/=3
    _,credit=next(kernels(ball,near,z))
    first=original['average3_directed'][:100]
    np.testing.assert_array_equal(weighted(credit,z,'scalar',first),original['average3_scalar'])
    paths={}
    for name in TESTS:
        for base in ['binary','directed']:
            paths[name+'_'+base]=original['average3_'+base]
        ids=weighted(credit,z,name,first,weight_fn=demand)
        assert len(ids)==len(np.unique(ids))==2000 and ids.min()>=0 and ids.max()<len(x)
        paths[name+'_scalar']=ids
        print(b,name,len(np.setdiff1d(ids,original['average3_scalar'])),flush=True)
    np.savez_compressed(HERE/f'discount_orders_{b}.npz',**paths)

def lock():
    records=[]
    for b in FIXED:
        paths=np.load(HERE/f'discount_orders_{b}.npz')
        prev=np.load(HERE/f'mix_orders_{b}.npz')
        for name in TESTS:
            for m in RULES:
                ids=paths[name+'_'+m]
                if m!='scalar':np.testing.assert_array_equal(ids,prev['average3_'+m])
                else:np.testing.assert_array_equal(ids[:100],prev['average3_scalar'][:100])
                records.append(dict(bank=b,geometry=name,method=m,radius=None,digest=sha(ids)))
    out=pd.DataFrame(records).to_csv(index=False).encode()
    dest=HERE/'discount_lock.csv'
    if dest.exists():assert dest.read_bytes()==out
    else:dest.write_bytes(out)
    print('Locked',len(records),hashlib.sha256(out).hexdigest())

if __name__=='__main__':
    for b in sys.argv[1:]:
        if b=='lock':lock()
        else:generate(b)
