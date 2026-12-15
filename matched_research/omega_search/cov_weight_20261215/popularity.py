"""Expected incoming votes as the only new target weight in three greedy algorithms."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import pilot, fraction, max_weight
from spread import bank_graph, kernels, HERE, RADII


def votes(graph):
    degree=np.diff(graph.indptr)
    assert degree.min()>0
    weight=np.asarray(graph.T @ (1./degree)).ravel()
    assert weight.min()>0
    np.testing.assert_allclose(weight.sum(),len(weight))
    return weight


def select(bank,g,h,pc,mh):
    k=next(iter(kernels(g,h)))[1]
    cache=max_weight.CACHE/bank
    assert json.loads((cache/'cache.json').read_text())['rbf_sha256']==max_weight.HASHES[bank]
    np.testing.assert_array_equal(np.load(cache/'first.npy'),mh[:100])
    for w,omega in [('unit',np.ones(g.shape[0])),('ball',votes(g)),('local',votes(h))]:
        integers=np.rint(100000*omega).astype(np.int64)
        assert integers.min()>0
        a=pilot.pick(g,np.zeros(len(omega),bool),integers,count=2000)
        b=fraction.lazy(k.multiply(integers).tocsr(),np.array([],int),2000)
        order,_=max_weight.Continuation(cache).query(omega,batch=1900)
        c=np.r_[mh[:100],order]
        if w=='unit':
            np.testing.assert_array_equal(a,pc)
            np.testing.assert_array_equal(b,np.load(HERE/f'coherence_{bank}.npz')['cold_spread'])
            np.testing.assert_array_equal(c,mh)
        else:
            for stem,ids in [('pc',a),('shared',b),('mh',c)]:
                assert len(np.unique(ids))==len(ids)==2000
                yield f'{stem}_incoming_{w}',ids
        print(bank,w,'selected',flush=True)


def run(bank):
    x,near,g,eligible,labels,test,truth=pilot.validated(bank)
    x=pilot.unit(x)
    meta=pilot.metadata(bank)
    g=bank_graph(bank,g)
    g.sort_indices()
    h,_=fraction.support(g,near)
    pc=np.load(HERE/f'spread_{bank}.npz')['plain']
    mh=np.load(pilot.ABL/f'long_grid/orders/{bank}/maxherding.npz')['ids'][:2000]
    histories=dict(select(bank,g,h,pc,mh))
    full=np.load(pilot.local(pilot.CASE[bank][1]),mmap_mode='r')
    val=np.setdiff1d(np.arange(len(full)),eligible)
    clean=np.load(pilot.local(Path(meta['annotations']['clean'][0])))
    query=pilot.unit(np.vstack([full[val],test]))
    ytrue=np.r_[clean[val],truth]
    rows=[]
    for name,hist in histories.items():
        sim=query@x[hist].T
        closest={b:sim[:,:b].argmax(1) for b in range(100,2001,100)}
        parent=mh if name.startswith('mh') else pc
        for c,y in labels.items():
            result=pilot.evaluate(name,bank,c,meta,eligible,y,hist,parent,x,query,ytrue,len(val),closest)
            rows.append(result.assign(radius=RADII[bank]))
    result=pd.concat(rows)
    result.to_csv(HERE/f'popularity_{bank}.csv',index=False,float_format='%.7f')
    np.savez_compressed(HERE/f'popularity_{bank}.npz',**histories)
    print(result.query("condition=='clean' and budget<=1400").groupby('method')[['one_nn','val_nn']].mean(),flush=True)

if __name__=='__main__':run(sys.argv[1])
