"""Only eligible geometry is exposed to an acquisition. Verify all 50k rows before slicing."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd

from fetch import CASE, CACHE, HERE, ARCHIVE, P, metadata

SHARED = HERE.parent / 'shared_replacements_20261212/original'
ANCHOR = Path('/cs/labs/daphna')
HUMAN_SHA = 'fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319'


def local(f):
    return CACHE/Path(f).relative_to(ANCHOR)


def digest(f):
    with f.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def matrix_pin(x):
    import io
    head = io.BytesIO()
    np.lib.format.write_array_header_1_0(head, np.lib.format.header_data_from_array_1_0(x))
    h = hashlib.sha256(head.getbuffer())
    h.update(memoryview(np.ascontiguousarray(x)).cast('B'))
    return h.hexdigest()


def membership(ids, y):
    h=hashlib.sha256()
    for v in (ids,y):
        a=np.ascontiguousarray(v,dtype=np.int64)
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def checked(f,pin):
    assert digest(f)==pin, f
    return np.load(f, mmap_mode='r', allow_pickle=False)


def validated(bank):
    from scipy import sparse
    view,train,balls = (local(f) for f in CASE[bank])
    meta = metadata(bank)
    pin = json.loads((SHARED/bank/'order_audit.json').read_text())
    truth = checked(view/'test_targets.npy',meta['test_targets_sha256'])
    test = checked(view/'test_features.npy',meta['test_features_sha256'])
    full = checked(train,pin['feature_sha256'])
    clean = np.load(train.with_name('train_targets.npy'),allow_pickle=False)
    annotations = {c:checked(local(f),h) for c,(f,h) in meta['annotations'].items()}
    np.testing.assert_array_equal(annotations['clean'],clean)
    if bank!='imagenet50':
        human = local(P/'cifar100n_expansion_20261129/inputs')
        assert clean.shape == annotations['cifar100n'].shape == (50000,)
        np.testing.assert_array_equal(np.load(human/'clean.npy',allow_pickle=False),clean)
        assert meta['annotations']['cifar100n'][1] == HUMAN_SHA
        assert annotations['cifar100n'].min()>=0 and annotations['cifar100n'].max()<100
    assert len(clean) == len(full) and len(truth)==len(test)==meta['test_count']
    assert meta['eligible_sha256']==pin['eligible_sha256']
    eligible = checked(local(Path(meta['source'])/'inputs/eligible.npy'),meta['eligible_sha256'])
    assert len(eligible)==len(set(eligible))==meta['eligible_count']
    assert min(eligible)>=0 and max(eligible)<len(clean)
    np.testing.assert_array_equal(clean[eligible],np.load(view/'train_targets.npy',allow_pickle=False))
    tx = full[eligible]
    assert matrix_pin(tx)==meta['feature_sha256']
    near = checked(local(P/'npc_region_agreement_20261212'/bank/'neighbors.npy'),pin['neighbors_sha256'])
    assert near.shape==(len(tx),13) and not (near==np.arange(len(tx))[:,None]).any()
    assert digest(balls)==pin['ball_sha256']
    if bank=='byol':
        with np.load(balls) as a:
            ii,jj=a['edges']
        graph=sparse.csr_matrix((np.ones(len(ii),dtype=bool),(ii,jj)),shape=(len(tx),len(tx)))
    else:
        graph=sparse.load_npz(balls).astype(bool).tocsr()
    assert graph.shape==(len(tx),len(tx)) and graph.diagonal().all()
    return tx,near,graph,eligible,{c:a[eligible] for c,a in annotations.items()},test,truth


def histories(bank, eligible):
    with np.load(local(P/'prototype_maxherding_20261211/confirmation/2026121201'/bank/'orders/sym20/maxherding.npz')) as h:
        maxorder = h['local'][:1400]
        np.testing.assert_array_equal(eligible[maxorder],h['rows'][:1400])
    if bank=='byol':
        raw = np.load(local(P/'cifar100_herding_20261119/study/trajectories/clean_uherding/inputs_1400/partitions/labeled_indices.npy'))
        inv = np.full(50000,-1)
        inv[eligible] = np.arange(len(eligible))
        uorder = inv[raw]
    else:
        with np.load(local(Path(metadata(bank)['source'])/'orders/clean/uherding.npz')) as h:
            uorder = h['local'][:1400]
            np.testing.assert_array_equal(eligible[uorder],h['rows'][:1400])
    orders={'maxherding':maxorder,'uherding':uorder}
    for name,arm in [('probcover','unit'),('shared_pc','shared_pc'),('independent_pc','independent_pc')]:
        with np.load(SHARED/bank/'orders'/(arm+'.npz')) as data:
            orders[name] = data['local']
            np.testing.assert_array_equal(eligible[orders[name]],data['rows'])
    return orders


def diagnose(bank):
    tx,near,graph,eligible,labels,test,truth=validated(bank)
    order = histories(bank,eligible)
    refs=pd.concat([pd.read_csv(ARCHIVE/'accuracy.csv'),pd.read_csv(SHARED/'accuracy.csv')])
    refs=refs.query('condition=="clean" and bank==@bank').set_index(['method','budget'])
    rows=[]
    count=np.diff(graph.indptr)
    for m,h in order.items():
        assert len(h)==len(np.unique(h))==1400 and h.min()>=0 and h.max()<len(tx)
        for b in range(100,1401,100):
            sel = h[:b]
            known = labels['clean'][sel]
            occurrence = np.bincount(known,minlength=len(np.unique(truth)))
            row=refs.loc[(m,b)]
            assert row.membership_key==membership(eligible[sel],known), (bank,b,m)
            rows.append(dict(bank=bank,method=m,budget=b,classes_seen=(occurrence>0).sum(),
                effective_classes=b*b/(occurrence**2).sum(),singletons=(occurrence==1).sum(),
                maximum=occurrence.max(),mean_degree=count[sel].mean(),covered=(graph[sel].getnnz(axis=0)>0).sum(),
                mlp=row.mlp,one_nn=row.one_nn, membership_key=row.membership_key))
    data=pd.DataFrame(rows)
    data.to_csv(HERE/(bank+'_locked_orders.csv'),index=False,float_format='%.6f')
    print(bank,tx.shape,'verified',len(rows),'ordered clean histories. Human vector:', 'cifar100n' in labels)
    print(data[data.budget.isin([100,400,1400])].drop(columns=['bank','membership_key','one_nn']).round(2).to_string(index=False),flush=True)


if __name__ == '__main__':
    for name in sys.argv[1:]:
        diagnose(name)
