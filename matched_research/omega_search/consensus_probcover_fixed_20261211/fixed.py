"""Fixed-radius counterpart of the calibrated ProbCover consensus pilot."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
P = Path('/cs/labs/daphna/tomn/projects')
ARM = 'pc_consensus_target_fixed065'
CASES = ('clean', 'sym20', 'sym30', 'sym40', 'sym50', 'cifar100n')
PILOT = P/'covherding_consensus_probcover_20261211/pilot.py'


def original():
    if hashlib.sha256(PILOT.read_bytes()).hexdigest() != 'ca22671bcdeffc9f0dd978f350b40447a88fc1a04ab371a52c5ebd113ad52d27':
        raise ValueError('Different original consensus ProbCover pilot')
    spec = importlib.util.spec_from_file_location('consensus_pc', PILOT)
    pilot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pilot)
    pilot.ROOT, pilot.METHOD = ROOT, ARM
    return pilot


def order(bank, pilot):
    import torch
    from scipy import sparse
    from geometry import source, sha
    from select_order import selectors
    from select_targets import nearest_other, targets, unit

    train, train_hash, rows, original_path, graph, _ = source(bank)
    meta = json.loads((pilot.BAL/bank/'geometry.json').read_text())
    known_graph = meta['reference_065']
    assert known_graph['differing_edges'] == 0 and sha(original_path) == known_graph['sha256']
    assert meta['feature_sha256'] == train_hash and meta['eligible_sha256'] == sha(rows)
    eligible = np.load(rows)
    src = P/'cifar100_covsplit_20261208'/bank
    np.testing.assert_array_equal(eligible, np.load(src/'inputs/eligible.npy'))
    if bank == 'byol':
        history = P/'cifar100_probcover_all_20261202/runs/clean/probcover/history.npz'
        geo = Path(json.loads((src/'plan.json').read_text())['geometry'])
    else:
        history, geo = src/'orders/geometry/probcover.npz', src/'geometry'
    with np.load(history) as h:
        expected = h['local' if 'local' in h else 'local_indices'][:1400]
        np.testing.assert_array_equal(eligible[expected], h['rows' if 'rows' in h else 'global_rows'][:1400])
    pc, published, _ = selectors()
    def acquire(g, expected=None):
        assert g.has_canonical_format and g.diagonal().all() and g.data.all()
        coo = g.tocoo()
        edges = np.stack((coo.row, coo.col))
        selected = np.empty(0, dtype=int)
        weights = np.ones(len(eligible))
        for b in range(100,1401,100):
            selected = np.r_[selected, pc.query(published, None, edges, selected, weights)]
            assert len(np.unique(selected)) == b
            if expected is not None:
                np.testing.assert_array_equal(selected, expected[:b])
        return selected

    acquire(graph, expected)
    common = pilot.module_at('native_backup_study', P/'covherding_two_representative_20261211/study.py')
    kernel = geo/'rbf.npy'
    assert sha(kernel) == common.KERNEL_SHA[bank]
    x = unit(np.ascontiguousarray(np.load(train,mmap_mode='r')[eligible]))
    z = torch.from_numpy(x)
    smooth = torch.from_numpy(targets(x, nearest_other(np.load(kernel,mmap_mode='r'))))
    blocks, added = [], 0
    for lo in range(0,len(z),128):
        within = (torch.cdist(z[lo:lo+128],smooth) < .65).numpy()
        i = np.arange(len(within))
        added += int((~within[i,lo+i]).sum())
        within[i,lo+i] = True
        blocks.append(sparse.csr_matrix(within))
    consensus = sparse.vstack(blocks,format='csr')
    selected = acquire(consensus)
    root = ROOT/bank
    dest = root/'orders'/f'{ARM}.npz'
    dest.parent.mkdir(parents=True,exist_ok=True)
    pc.save_npz(dest, local=selected, rows=eligible[selected])
    audit = dict(bank=bank, method=ARM, radius=.65, direct_reference_replay=len(expected),
                 original_edges=graph.nnz, consensus_edges=consensus.nnz, added_self_edges=added,
                 source_graph_sha256=sha(original_path), source_order_sha256=sha(history),
                 order_sha256=sha(dest), feature_sha256=train_hash, eligible_sha256=sha(rows),
                 first100_overlap=int(np.isin(selected[:100],expected[:100]).sum()))
    (root/'order_audit.json').write_text(json.dumps(audit,indent=2))
    print(audit,flush=True)


def run(bank, stage, index):
    pilot = original()
    if stage == 'order':
        return order(bank,pilot)
    if stage == 'nearest':
        return pilot.nearest(bank)
    native = pilot.module_at('native_backup_study',P/'covherding_two_representative_20261211/study.py')
    native.METHOD, native.ROOT = ARM, ROOT
    if stage in ('fit','export'):
        allowed = json.loads((ROOT/bank/'gate.json').read_text())['native_conditions']
        if not allowed or not set(allowed) <= set(CASES):
            raise ValueError('Native fitting requires a passing 1NN scope')
        native.task_list = lambda _: [(c, ARM) for c in allowed]
    native.evaluate(bank,stage,index)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('bank',choices=('byol','simclr'))
    cli.add_argument('stage',choices=('order','prepare','nearest','fit','export'))
    cli.add_argument('index',type=int,nargs='?')
    args = cli.parse_args()
    run(args.bank,args.stage,args.index)
