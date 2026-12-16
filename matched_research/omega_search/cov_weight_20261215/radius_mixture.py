"""Freeze the three proxy variants, plus the direct credit mixtures from the earlier grid."""
import sys
import hashlib
import numpy as np
import pandas as pd
from pool_radius import HERE,FIXED,inputs,radii,build,graph,kernels,lazy,weighted,sha,RULES
from direction_anchor import RADII
from radius_confidence import decision,METHODS
from averaged import mean_ball

TESTS=[*METHODS,'average7','average3']
def generate(b):
    rule=decision()
    selected=rule[(rule.bank==b)&rule.chosen].set_index('geometry').radius.to_dict()
    x,_,_,_,y,frozen,_,near,z,_=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    old=np.load(HERE/f'scale_{b}.npz')
    earlier=np.load(HERE/f'pool_radius_{b}.npz')
    average=np.load(HERE/f'average_{b}.npz')
    same=int(pd.read_csv(HERE/f'pool_proxy_{b}.csv').query('chosen==True').radius.item())
    orders={same:[earlier['proxy_'+m] for m in RULES]}
    grid=list(radii(b))
    edge=build(x,grid)
    anchor=grid.index(RADII[b])+1
    assert (graph(edge,anchor)!=frozen).nnz<=10
    records=[];paths={}
    for method in TESTS:
        r=selected.get(method,method)
        if r not in orders:
            if isinstance(r,str):
                size=int(r[-1])
                ball=mean_ball(edge,list(range(1,8)) if size==7 else [3,4,5],anchor,frozen)
                count=ball.copy()
                count.data=np.rint(count.data).astype(np.int32)
                ball.data/=size
                native=average[f'ball{size}_plain']
                shared=average[f'ball{size}_directed']
            else:
                ball=frozen if r==RADII[b] else graph(edge,grid.index(r)+1)
                count=ball.astype(np.int32)
                native=old[f'plain_{r}']
                shared=old[f'cold_source_{r}']
            _,credit=next(kernels(ball,near,z))
            np.testing.assert_array_equal(lazy(count,np.array([],int),2000),native)
            np.testing.assert_array_equal(lazy(credit,np.array([],int),2000),shared)
            scalar=weighted(credit,z,'scalar',shared[:100])
            if r==FIXED[b]:
                np.testing.assert_array_equal(scalar,np.load(HERE/f'direction_{b}.npz')['directed_scalar'])
            orders[r]=[native,shared,scalar]
            del credit,count,ball
        for m,ids in zip(RULES,orders[r]):
            assert len(ids)==len(np.unique(ids))==2000 and ids.min()>=0 and ids.max()<len(x)
            paths[method+'_'+m]=ids
            records.append(dict(bank=b,geometry=method,method=m,radius=(None if isinstance(r,str) else r/1000),digest=sha(ids)))
        print(b,method,r,'verified',flush=True)
    pd.DataFrame(records).to_csv(HERE/f'mix_choice_{b}.csv',index=False,float_format='%.12f')
    np.savez_compressed(HERE/f'mix_orders_{b}.npz',**paths)

def lock():
    t=pd.concat([pd.read_csv(HERE/f'mix_choice_{b}.csv') for b in FIXED],ignore_index=True)
    assert len(t)==75 and not t.duplicated(['bank','geometry','method']).any()
    for b in FIXED:
        orders=np.load(HERE/f'mix_orders_{b}.npz')
        for row in t[t.bank.eq(b)].itertuples():
            assert sha(orders[row.geometry+'_'+row.method])==row.digest
        for g in TESTS:
            np.testing.assert_array_equal(orders[g+'_directed'][:100],orders[g+'_scalar'][:100])
    for name,table in [('mix_lock',t),('mix_criteria',decision())]:
        dest=HERE/f'{name}.csv'
        out=table.to_csv(index=False,float_format='%.12f').encode()
        if dest.exists():assert dest.read_bytes()==out
        else:dest.write_bytes(out)
        print(name,hashlib.sha256(out).hexdigest())

if __name__=='__main__':
    for b in sys.argv[1:]:
        if b=='lock':lock()
        else:generate(b)
