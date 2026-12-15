"""Additional evaluation points for existing classifier panels on matched inputs."""
from common import *
import sys,csv,time
def tasks(idx,kind):
    b,c=TASKS[idx-(3 if kind=='uherding' else 0)]
    if kind=='static':
        return b,c,['maxherding','probcover']+(['random'] if b=='byol' and c in ('clean','cifar100n') else [])
    return b,c,[kind]
def choices(b,c,arm,el):
    if arm=='npc':
        for n in ENDPOINTS:
            path=history(b,f'npc_{c}_{n}')
            if not path.is_file():
                if (ROOT/'private'/b/c/'empty.json').exists():break
                raise FileNotFoundError(path)
            with np.load(path) as x:
                assert len(x['acquired'])==n
                np.testing.assert_array_equal(x['acquired'][x['mask']],x['ids'])
                yield n,x['ids']
    else:
        full=(np.random.default_rng(0).permutation(len(el))[:10000] if arm=='random' else
              get(b,arm+('_'+c if arm=='uherding' else '')))
        assert len(np.unique(full))==len(full)==10000
        for n in ENDPOINTS:yield n,full[:n]
def rows(b,c,arm,m,el):
    from itertools import chain
    y=arr(*m['annotations'][c])[el]
    for budget,ids in choices(b,c,arm,el):
        assert 0<len(ids)<=budget and ids.min()>=0 and ids.max()<len(el) and len(np.unique(ids))==len(ids)
        known=y[ids]
        radius=m['radius'] if arm=='probcover' else .65 if arm=='npc' else ''
        row=dict(bank=b,method=arm,condition=c,budget=budget,seed=0,draw=0,radius=radius,
                 membership_key=key(el[ids],known),annotation_sha256=m['annotations'][c][1],
                 fitted_count=len(ids),test_count=m['test_count'],classes_seen=len(np.unique(known)))
        yield row,ids,known
def write(path,data):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.pending')
    with tmp.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(data)
    tmp.replace(path)
def evaluate(i,kind):
    import transfer
    import heads
    t=transfer.original(False)
    b,c,arms=tasks(i,kind)
    m,el=checked(b)
    view=Path(m['view'])
    z=arr(view/'train_features.npy',m['feature_sha256'])
    test=arr(view/'test_features.npy',m['test_features_sha256'])
    truth=arr(view/'test_targets.npy',m['test_targets_sha256'])
    geom=read(P/'classifier_grid_20261212/npc'/b/'geometry.json')
    folder=Path(geom['origin'])
    info=read(folder/'manifest.json')
    assert info['neighbor_hash']==geom['neighbor_hash']==m['neighbor_hash']
    maps={}
    for n in ['local','global']:
        names=[n+'_'+s+'.npy' for s in ['train','test']]
        maps[n]=tuple(arr(folder/s,info['files'][s]) for s in names)
    x,q=t['unit'](z),t['unit'](test)
    mu=z.mean(0,dtype=np.float64)
    query=test.astype(np.float64)
    simple= heads.unit(query-mu)
    for arm in arms:
        dst=ROOT/'panels'/b/f'{arm}_{c}.csv'
        scores=[]
        start=time.monotonic()
        for row,ids,y in rows(b,c,arm,m,el):
            pred={n:t['predict'](u,v[:len(truth)],ids,y) for n,(u,v) in maps.items()}
            pred['one_nn']=y[(q@x[ids].T).argmax(1)]
            if arm!='random':
                pred.update(heads.classify(heads.Task(z[ids],query),y,query,heads.unit(z[ids]-mu),simple))
                pred['cosine']=t['predict'](heads.unit(x-x.mean(axis=0,dtype=np.float64)),heads.unit(q-x.mean(axis=0,dtype=np.float64)),ids,y)
            scores.append(dict(**row,**{n:100*float((v==truth).mean()) for n,v in pred.items()}))
            write(dst,scores)
            print(b,c,arm,row['budget'],round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':evaluate(int(sys.argv[1]),sys.argv[2])
