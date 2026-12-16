"""One change to online discounting. Measure selected mass relative to unlabeled mass."""
import hashlib
import sys
import numpy as np
import pandas as pd
from immediate import HERE,inputs,FIXED,kernels,mean_ball,radii,build,RADII,immediate,sha,RULES
from direction import mass

TESTS=['density3','density1']
def normalizer(z):
    z=z.astype(np.float64,copy=False)
    return mass(z,np.arange(len(z)))*(z.shape[1]/len(z))

def run(b):
    x,_,_,_,y,frozen,_,near,z,_=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    prev=np.load(HERE/f'immediate_orders_{b}.npz')
    scale=normalizer(z)
    paths={}
    for name in TESTS:
        tag='now'+name[-1]
        g=frozen
        if name=='density3':
            grid=list(radii(b))
            g=mean_ball(build(x,grid),[3,4,5],grid.index(RADII[b])+1,frozen)
            g.data/=3
        _,k=next(kernels(g,near,z))
        for m in ['binary','directed']:paths[name+'_'+m]=prev[tag+'_'+m]
        ids=immediate(k,z,normalizer=scale)
        assert len(set(ids))==len(ids)==2000 and ids[0]==prev[tag+'_scalar'][0]
        paths[name+'_scalar']=ids
        print(b,name,len(np.setdiff1d(ids,prev[tag+'_scalar'])),np.round(np.quantile(scale,[.1,.5,.9]),3),flush=True)
        del k,g
    np.savez_compressed(HERE/f'density_orders_{b}.npz',**paths)

def lock():
    records=[]
    for b in FIXED:
        orders=np.load(HERE/f'density_orders_{b}.npz')
        prev=np.load(HERE/f'immediate_orders_{b}.npz')
        for key in TESTS:
            for m in RULES:
                ids=orders[key+'_'+m]
                if m!='scalar':np.testing.assert_array_equal(ids,prev['now'+key[-1]+'_'+m])
                records.append(dict(bank=b,geometry=key,method=m,radius=RADII[b]/1000 if key.endswith('1') else None,digest=sha(ids)))
    out=pd.DataFrame(records).to_csv(index=False,float_format='%.12f').encode()
    dest=HERE/'density_lock.csv'
    if dest.exists():assert dest.read_bytes()==out
    else:dest.write_bytes(out)
    print('Locked',len(records),hashlib.sha256(out).hexdigest())

if __name__=='__main__':
    for b in sys.argv[1:]:
        if b=='lock':lock()
        else:run(b)
