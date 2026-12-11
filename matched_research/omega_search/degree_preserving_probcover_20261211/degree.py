"""Change which representatives can cover each smoothed target, holding target degree fixed."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
P = Path('/cs/labs/daphna/tomn/projects')
ARM = 'pc_target_fixed_degree'
CASES = ('clean','sym20','sym30','sym40','sym50','cifar100n')
BANKS = ('byol','simclr','imagenet50')


def representatives(distance, target, degree):
    """Include self and find exactly degree−1 other IDs with stable ties at the cutoff."""
    n = len(distance)
    if not 1 <= degree <= n or not 0 <= target < n:
        raise ValueError('Invalid target or archived indegree')
    if degree == 1:
        return np.array([target])
    distance[target] = np.inf
    count = degree-1
    cutoff = np.partition(distance,count-1)[count-1]
    closer = np.flatnonzero(distance < cutoff)
    tied = np.flatnonzero(distance == cutoff)
    return np.r_[target,closer,tied[:count-len(closer)]]


def self_check():
    rng = np.random.default_rng(37)
    for n in (4,9,17):
        coords = rng.integers(-2,3,(n,3)); raw = np.linalg.norm(coords[:,None]-coords[None,:],axis=2)
        graph = raw < 2.2
        for target in range(n):
            for q in range(1,n+1):
                selected = representatives(raw[:,target].copy(),target,q)
                expected = sorted((i for i in range(n) if i!=target),key=lambda i:(raw[i,target],i))[:q-1]
                assert set(selected)=={target,*expected} and len(selected)==q
            q = int(graph[:,target].sum())
            assert set(representatives(raw[:,target].copy(),target,q)) == set(np.flatnonzero(graph[:,target]))
            if n<=9:
                B = 2; smoothed = rng.uniform(size=n)
                ids = set(representatives(smoothed,target,q))
                misses = sum(ids.isdisjoint(sample) for sample in itertools.combinations(range(n),B))
                assert misses == math.comb(n-q,B)


def fixed_study():
    import fixed
    return fixed.original()


def order(bank):
    import torch
    from scipy import sparse
    from geometry import source, sha
    from select_order import selectors
    from select_targets import nearest_other, targets, unit

    self_check()
    pilot = fixed_study()
    train,train_sha,rows_file,old_file,raw,_ = source(bank)
    meta = json.loads((pilot.BAL/bank/'geometry.json').read_text())
    assert sha(old_file) == meta['reference_065']['sha256'] and sha(rows_file) == meta['eligible_sha256']
    assert train_sha == meta['feature_sha256'] and raw.nnz == meta['reference_065']['edges']
    src = P/'imagenet50_covsplit_20261208' if bank=='imagenet50' else P/'cifar100_covsplit_20261208'/bank
    eligible = np.load(rows_file)
    np.testing.assert_array_equal(eligible,np.load(src/'inputs/eligible.npy'))
    if bank=='byol':
        order_file = P/'cifar100_probcover_all_20261202/runs/clean/probcover/history.npz'
        geometry = Path(json.loads((src/'plan.json').read_text())['geometry'])
    else:
        order_file = src/'orders'/('clean' if bank=='imagenet50' else 'geometry')/'probcover.npz'
        geometry = src/'geometry'
    with np.load(order_file) as hist:
        original = hist['local' if 'local' in hist else 'local_indices'][:1400]
        np.testing.assert_array_equal(eligible[original],hist['rows' if 'rows' in hist else 'global_rows'][:1400])
    pc,released,_ = selectors()
    def acquire(graph, replay=None):
        coo = graph.tocoo()
        edges = np.stack((coo.row,coo.col))
        history = np.empty(0,dtype=int)
        for b in range(100,1401,100):
            history = np.r_[history,pc.query(released,None,edges,history,np.ones(len(eligible)))]
            if replay is not None:
                np.testing.assert_array_equal(history,replay[:b])
        assert len(np.unique(history)) == 1400
        return history

    acquire(raw,original)
    common = pilot.module_at('native_backup_study',P/'covherding_two_representative_20261211/study.py')
    kernel_path = geometry/'rbf.npy'
    assert sha(kernel_path) == common.KERNEL_SHA[bank]
    x = unit(np.ascontiguousarray(np.load(train,mmap_mode='r')[eligible]))
    z = torch.from_numpy(x)
    t = torch.from_numpy(targets(x,nearest_other(np.load(kernel_path,mmap_mode='r'))))
    raw_columns = raw.tocsc()
    assert raw_columns.has_canonical_format and raw_columns.diagonal().all()
    ptr = raw_columns.indptr
    degrees = np.diff(ptr)
    candidates = np.empty(raw_columns.nnz,dtype=np.int32)
    for lo in range(0,len(z),128):
        dist = torch.cdist(t[lo:lo+128],z).numpy()
        for j,row in enumerate(dist,lo):
            candidates[ptr[j]:ptr[j+1]] = representatives(row,j,int(degrees[j]))
    graph = sparse.csc_matrix((np.ones(len(candidates),bool),candidates,ptr.copy()),shape=raw.shape).tocsr()
    graph.sort_indices()
    assert graph.has_canonical_format and graph.nnz==raw.nnz and graph.diagonal().all()
    np.testing.assert_array_equal(np.asarray(graph.sum(axis=0)).ravel(),degrees)
    changed = (graph!=raw).nnz//2
    assert 0 < changed <= raw.nnz
    selected = acquire(graph)
    dest = ROOT/bank/'orders'/f'{ARM}.npz'
    dest.parent.mkdir(parents=True,exist_ok=True)
    pc.save_npz(dest,local=selected,rows=eligible[selected])
    audit = dict(bank=bank,radius=.65,direct_reference_replay=len(original),targets=len(degrees),
        original_edges=raw.nnz,candidate_edges=graph.nnz,targets_with_changed_degree=0,
        changed_representative_edges=changed,self_only_targets=int((degrees==1).sum()),
        source_graph_sha256=sha(old_file),source_order_sha256=sha(order_file),order_sha256=sha(dest),
        raw_degree_vector_sha256=hashlib.sha256(degrees.astype('<i8').tobytes()).hexdigest(),
        first100_overlap=int(np.isin(selected[:100],original[:100]).sum()))
    (ROOT/bank/'order_audit.json').write_text(json.dumps(audit,indent=2))
    print(audit,flush=True)


def run(bank,stage,index):
    if stage=='order': return order(bank)
    pilot = fixed_study()
    pilot.ROOT, pilot.METHOD = ROOT, ARM
    if stage=='nearest': return pilot.nearest(bank)
    native = pilot.module_at('native_backup_study',P/'covherding_two_representative_20261211/study.py')
    native.METHOD,native.ROOT = ARM,ROOT
    if stage in ('fit','export'):
        allowed=json.loads((ROOT/bank/'gate.json').read_text())['native_conditions']
        if not allowed or not set(allowed)<=set(CASES): raise ValueError('Closed 1NN gate')
        native.task_list=lambda _: [(c,ARM) for c in allowed]
    native.evaluate(bank,stage,index)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('bank',choices=BANKS)
    cli.add_argument('stage',choices=('order','prepare','nearest','fit','export'))
    cli.add_argument('index',type=int,nargs='?')
    args=cli.parse_args()
    run(args.bank,args.stage,args.index)
