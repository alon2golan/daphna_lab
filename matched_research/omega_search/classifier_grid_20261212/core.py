"""Hold the selected, observed labels fixed and change only the downstream classifier."""
import ast
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from fetch_orders import HERE, CACHE, source
from bank import validated, ARCHIVE, histories, local, metadata, digest, membership
sys.path.insert(0,str(HERE.parent/'prototype_transfer_20261211'))
import transfer

LIB=HERE.parent
PRIMARY=('maxherding','uherding','probcover')
ALL=(*PRIMARY,'pc_calibrated')
INDEX=['method','condition','budget','seed']
BUDGETS=list(range(100,2001,100))


def frozen():
    scope={'np':np}
    for module,functions in (('score.py',('unit',)),('geometry.py',('local_residuals','transform')),
                             ('prototypes.py',('predict',))):
        path=LIB.parent/'local_evidence'/module
        assert digest(path)==transfer.PINS[module]
        for fn in ast.parse(path.read_text()).body:
            if isinstance(fn,ast.FunctionDef) and fn.name in functions:
                exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),'exec'),scope)
    return scope


def transforms(train,test,bank,ops):
    nearpath=CACHE/f'{bank}_exact13.npy'
    if not nearpath.exists():
        np.save(nearpath,transfer.neighbors(train))
    near=np.load(nearpath)
    h=hashlib.sha256(near.astype('<i4').tobytes()).hexdigest()
    assert h==json.loads((LIB/'prototype_maxherding_20261211'/bank/'audit.json').read_text())['neighbor_hash']
    z=ops['unit'](train)
    x=ops['unit'](test)
    mu=z.mean(axis=0,dtype=np.float64)
    result={}
    for name,peers in (('local',near),('global',None)):
        support,held=ops['transform'](z,x,peers)
        result[name]=tuple(ops['unit'](a-mu).astype(np.float32) for a in (support,held))
        del support,held
    return result


def labeled(bank,method,c,eligible,labels):
    if method=='pc_calibrated':
        f=CACHE/'calibration'/bank/'orders/pc_calibrated.npz'
    elif method=='uherding' and bank!='byol':
        f=local(Path(metadata(bank)['source'])/'orders'/c/'uherding.npz')
    else:
        f=local(source(bank,method,c if method=='uherding' else 'clean'))
    if f.suffix=='.npy':
        inv=np.full(50000,-1,dtype=np.int64)
        inv[eligible]=np.arange(len(eligible))
        ids=inv[np.load(f)]
    else:
        with np.load(f) as h:
            ids=h['local' if 'local' in h else 'local_indices']
            np.testing.assert_array_equal(eligible[ids],h['rows' if 'rows' in h else 'global_rows'])
            if 'known' in h and method=='uherding':
                np.testing.assert_array_equal(labels[ids],h['known'])
    assert len(ids)==len(np.unique(ids)) and len(ids) in (1400,2000)
    assert min(ids)>=0 and max(ids)<len(eligible)
    return ids


def plural(votes):
    # Sorted closest-first. A tie in counts goes to the nearest member of a tied class.
    counts=(votes[:,:,None]==votes[:,None,:]).sum(axis=2)
    return votes[np.arange(len(votes)),counts.argmax(axis=1)]


def gallery(train,test,ids):
    """Stable top five at every prefix. Preserve full cosine order even at a tied fifth."""
    z=train[ids]
    near=np.empty((len(ids)//100,len(test),5),dtype=np.int64)
    for lo in range(0,len(test),512):
        x=test[lo:lo+512]
        s=(z@x.T).T.copy()
        retained=np.empty((len(x),0),int)
        for ix,b in enumerate(range(100,len(ids)+1,100)):
            choices=np.concatenate((retained,np.broadcast_to(np.arange(b-100,b),(len(x),100))),axis=1)
            score=np.take_along_axis(s,choices,axis=1)
            order=np.argsort(-score,axis=1,kind='stable')[:,:5]
            retained=np.take_along_axis(choices,order,axis=1)
            near[ix,lo:lo+len(x)]=ids[retained]
            np.testing.assert_array_equal(near[ix,lo],ids[np.argsort(-s[0,:b],kind='stable')[:5]])
    return near


def original(bank):
    raw=pd.read_csv(LIB/f'adaptive_coverage/split_20261208/exports/{bank}/accuracy.csv')
    refs=pd.read_csv(ARCHIVE/'accuracy.csv').query("bank==@bank")
    table=pd.concat([raw[raw.method.isin(PRIMARY)],refs[refs.method=='pc_calibrated']],ignore_index=True)
    assert not table.duplicated(INDEX).any()
    out=table.set_index(INDEX)
    prev=refs[refs.method.isin(ALL)].set_index(INDEX)
    check=out.loc[prev.index]
    for col in ('annotation_sha256','membership_key'):
        assert check[col].eq(prev[col]).all()
    np.testing.assert_allclose(check[['mlp','one_nn']],prev[['mlp','one_nn']],atol=1e-5)
    return out


def run(bank):
    ops=frozen()
    train,_,_,eligible,observations,test,truth=validated(bank)
    raw=original(bank)
    history=histories(bank,eligible)
    fields=metadata(bank)['annotations']
    radius=json.loads((LIB/'balanced_coverage_20261211/calibration'/bank/'geometry.json').read_text())['radius']
    maps=transforms(train,test,bank,ops)
    train,test=ops['unit'](train),ops['unit'](test)
    audit=[]
    rows=[]
    for method in ALL:
        cache={}
        for case, labels in observations.items():
            ids=labeled(bank,method,case,eligible,labels)
            if method in ('maxherding','probcover') or (method=='uherding' and case=='clean'):
                np.testing.assert_array_equal(ids[:1400],history[method])
            order_hash=hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest()
            if order_hash not in cache:
                cache={order_hash:gallery(train,test,ids)}
            nn=cache[order_hash]
            for step,b in enumerate(BUDGETS[:len(ids)//100]):
                known=labels[ids[:b]]
                pin=membership(eligible[ids[:b]],known)
                row=raw.loc[(method,case,b,0)]
                assert pin==row.membership_key and fields[case][1]==row.annotation_sha256,(bank,method,case,b)
                assert np.isin(nn[step],ids[:b]).all()
                nearest=labels[nn[step]]
                one=100*np.mean(nearest[:,0]==truth)
                five=100*np.mean(plural(nearest)==truth)
                predicts={key:100*np.mean(ops['predict'](*pair,ids[:b],known)==truth) for key,pair in maps.items()}
                audit.append(dict(bank=bank,condition=case,method=method,budget=b,old_one_nn=row.one_nn,
                                  replay_one_nn=one,difference=round(one-row.one_nn,6)))
                rows.append(dict(bank=bank,method=method,condition=case,budget=b,seed=0,
                    membership_key=pin,annotation_sha256=fields[case][1],fitted_count=b,
                    **predicts,one_nn=row.one_nn,mlp=row.mlp,five_nn=five,test_count=len(test),
                    radius=radius if method=='pc_calibrated' else .65 if method=='probcover' else np.nan))
        print(bank,method,'through',len(ids),'labels',len(rows),'rows',flush=True)
    paired=pd.DataFrame(rows)
    assert len(paired)==len(raw)
    ref=pd.read_csv(LIB/'prototype_common_head_20261211'/bank/'accuracy.csv')
    keys=INDEX+['membership_key','annotation_sha256','bank','test_count']
    sample=paired.merge(ref,on=keys,validate='one_to_one')
    diff=sample.local-sample.accuracy
    check=pd.DataFrame(audit)
    dest=HERE/'main'/bank
    dest.mkdir(parents=True,exist_ok=True)
    check[check.difference!=0].to_csv(dest/'nn_boundary.csv',index=False,float_format='%.6f')
    sample.loc[diff.abs()>1e-6,INDEX+['local','accuracy']].to_csv(dest/'prototype_boundary.csv',index=False,float_format='%.6f')
    print(bank,'old local',len(sample), 'different',int((diff.abs()>1e-6).sum()),'max diff',diff.abs().max(),
          'old 1NN max diff',check.difference.abs().max(),flush=True)
    assert len(sample)>=14*4*5 and diff.abs().max()<=.04001 and check.difference.abs().max()<=.04001
    paired.to_csv(dest/'accuracy.csv',index=False,float_format='%.6f')


if __name__=='__main__':
    np.testing.assert_array_equal(plural(np.array([[2,1,0,1,2],[3,1,0,1,0],[0,1,2,3,4]])),[2,1,0])
    for bank in sys.argv[1:]:
        run(bank)
