"""Refresh the scalar discount on the prior validation and finer PC grids."""
import hashlib
import sys
import numpy as np
import pandas as pd
from immediate import immediate,FIXED,RADII,HERE,kernels,inputs,sha,RULES
from direction_repeat import VALID,changed_graph
from direction import lazy

SCHEDULES={'nowvalid':VALID,'nowfine':FIXED}

def run(b):
    x,_,_,_,y,frozen,_,near,z,_=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    anchor=np.load(HERE/f'immediate_orders_{b}.npz')
    old=np.load(HERE/f'scale_{b}.npz')
    orders={RADII[b]:anchor['now1_scalar']}
    out={}
    for key,grid in SCHEDULES.items():
        r=grid[b]
        plain=old[f'plain_{r}']
        shared=old[f'cold_source_{r}']
        if r not in orders:
            ball=changed_graph(b,x,r)
            _,k=next(kernels(ball,near,z))
            np.testing.assert_array_equal(lazy(k,np.array([],int),2000),shared)
            orders[r]=immediate(k,z)
            del k
        ids=orders[r]
        assert len(set(ids))==2000 and ids[0]==shared[0]
        if r==RADII[b]:
            np.testing.assert_array_equal(plain,anchor['now1_binary'])
            np.testing.assert_array_equal(shared,anchor['now1_directed'])
        for m,path in zip(RULES,[plain,shared,ids]):out[key+'_'+m]=path
    np.savez_compressed(HERE/f'moved_orders_{b}.npz',**out)
    print(b,'radii',list(orders),flush=True)

def lock():
    raw=pd.read_csv(HERE/'scale_validation.csv').query('rule=="plain" and chosen==True')
    assert raw.set_index('bank').radius.to_dict()==VALID
    assert pd.read_csv(HERE/'immediate_pc.csv').groupby('bank').fixed_r.first().to_dict()==FIXED
    records=[]
    for b in FIXED:
        orders=np.load(HERE/f'moved_orders_{b}.npz')
        for key,grid in SCHEDULES.items():
            for m in RULES:
                ids=orders[key+'_'+m]
                records.append(dict(bank=b,geometry=key,method=m,radius=grid[b]/1000,digest=sha(ids)))
    out=pd.DataFrame(records).to_csv(index=False,float_format='%.12f').encode()
    dest=HERE/'moved_lock.csv'
    if dest.exists():assert dest.read_bytes()==out
    else:dest.write_bytes(out)
    print('Locked',len(records),hashlib.sha256(out).hexdigest())

if __name__=='__main__':
    for b in sys.argv[1:]:
        if b=='lock':lock()
        else:run(b)
