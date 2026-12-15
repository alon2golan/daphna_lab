"""Run frozen readouts and the study's original MLP after each new acquisition history."""
from pathlib import Path
import sys
import numpy as np
from common import P,read,key,digest,arr,checked
from plan import ARMS,TASKS,HERE,BUDGETS
from benchmark import write


def histories(i, include_all=False):
    arm,c=TASKS[i]
    m,el=checked('imagenet50')
    y=arr(*m['annotations'][c])[el]
    folder=HERE/'runs'/arm/c
    status=read(folder/'status.json')
    stop=status['empty']
    assert status['complete']==[b for b in BUDGETS if stop is None or b<stop]
    prev=np.empty(0,dtype=int)
    for n in status['complete']:
        record=read(folder/f'{n:05d}.json')
        with np.load(folder/f'{n:05d}.npz',allow_pickle=False) as f:
            acq=f['acquired']
            ids=f['ids']
            assert len(acq)==len(np.unique(acq))==n
            assert acq.min()>=0 and acq.max()<len(el)
            np.testing.assert_array_equal(y[acq],f['observed'])
            np.testing.assert_array_equal(acq[f['mask']],ids)
            np.testing.assert_array_equal(acq[:len(prev)],prev)
        prev=acq
        assert record['membership']==key(el[ids],y[ids])
        assert record['annotations']==m['annotations'][c][1]
        assert record['budget']==n and record['kept']==len(ids)
        sets={'kept':ids}
        if include_all:
            sets['all']=acq
        for policy,chosen in sets.items():
            labels=y[chosen]
            row=dict(bank='imagenet50',method=arm,condition=c,budget=n,seed=0,draw=0,
                     radius=ARMS[arm][1],subset=policy,annotation_sha256=record['annotations'],
                     membership_key=key(el[chosen],labels),fitted_count=len(chosen),
                     classes_seen=len(np.unique(labels)),test_count=m['test_count'])
            if policy=='kept':
                row['npc_linear']=record['linear']
            else:
                row['npc_linear']=''
            yield row,chosen,labels


def prototypes(i):
    import transfer
    frozen=transfer.original(False)
    m,el=checked('imagenet50')
    view=Path(m['view'])
    bank=frozen['unit'](arr(view/'train_features.npy',m['feature_sha256']))
    queries=frozen['unit'](arr(view/'test_features.npy',m['test_features_sha256']))
    truth=arr(view/'test_targets.npy',m['test_targets_sha256'])
    geo=read(P/'classifier_grid_20261212/npc/imagenet50/geometry.json')
    root=Path(geo['origin'])
    info=read(root/'manifest.json')
    assert info['neighbor_hash']==geo['neighbor_hash']==m['neighbor_hash']
    maps={}
    for head in ('local','global'):
        maps[head]=tuple(arr(root/k,info['files'][k]) for k in (head+'_train.npy',head+'_test.npy'))
    arm,case=TASKS[i]
    out=[]
    for row,ids,obs in histories(i,True):
        pred={k:frozen['predict'](u,v[:len(truth)],ids,obs) for k,(u,v) in maps.items()}
        pred['one_nn']=obs[(queries@bank[ids].T).argmax(1)]
        scores={k:100*float(np.mean(val==truth)) for k,val in pred.items()}
        # Compute retrospective purity after predictions.
        correct=arr(*m['annotations']['clean'])[el[ids]]==obs
        out.append(dict(**row,correct_labels=int(correct.sum()),**scores))
        write(HERE/'panels'/f'{arm}_{case}.csv',out)
        print('Saved',arm,case,row['budget'],row['subset'],flush=True)


def mlp(i):
    import native_fit
    # Supply the new rows and a separate destination, keeping the trainer and
    # validation split exactly as in the native classifier extension.
    arm,c=TASKS[i]
    native_fit.ROOT=HERE
    native_fit.tasks=lambda idx,kind:('imagenet50',c,[arm])
    native_fit.rows=lambda *args:histories(i)
    native_fit.run(i,'npc')


if __name__=='__main__':
    idx=int(sys.argv[1])
    if sys.argv[2]=='panel':
        prototypes(idx)
    elif sys.argv[2]=='mlp':
        mlp(idx)
    else:
        raise ValueError(sys.argv[2])
