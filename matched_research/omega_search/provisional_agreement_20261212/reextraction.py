"""Repeat the frozen ProbCover agreement rule on a separately extracted feature bank."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from scipy import sparse

HERE = Path(__file__).resolve().parent
RECOVERY = HERE.parent / 'local_bank_recovery_20261212'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def acquire(bank, folder):
    from acquire import update_owners, weights
    source = HERE.parent / 'augmentation_stability_20261212/acquire.py'
    sys.path.insert(0, str(source.parent))
    spec = importlib.util.spec_from_file_location('agreement_pinned_probcover', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    query, plain, weighted = module.stock_query()
    data = Path('/private/tmp/local-bank-recovery-20261212') / bank
    receipt = json.loads((RECOVERY / f'{bank}_geometry.json').read_text())
    for name in ('balls.npz', 'kernel.npy', 'neighbors13.npy', 'orders/probcover.npy'):
        assert digest(data / name) == receipt['files'][name]
    kernel = np.load(data / 'kernel.npy', mmap_mode='r')
    near = np.load(data / 'neighbors13.npy')
    edges = np.stack(sparse.load_npz(data / 'balls.npz').nonzero())
    baseline = np.load(data / 'orders/probcover.npy')
    unit = np.ones(len(kernel))
    selected = np.empty(0, dtype=np.int64)
    best = np.zeros(len(kernel))
    owner = np.full(len(kernel), -1, dtype=np.int64)
    trace = []
    for start in range(0, 1400, 100):
        for implementation in (None, weighted):
            replay = query(plain, implementation, edges, baseline[:start], unit)
            np.testing.assert_array_equal(replay, baseline[start:start + 100])
        proposed = np.asarray(query(plain, None, edges, selected, unit))
        future_owner = owner.copy()
        update_owners(kernel, proposed, best.copy(), future_owner)
        w = weights(future_owner, near)
        picked = np.asarray(query(plain, weighted, edges, selected, w))
        assert len(np.unique(picked)) == 100 and not np.intersect1d(selected, picked).size
        selected = np.r_[selected, picked]
        update_owners(kernel, picked, best, owner)
        trace.append(dict(budget=len(selected), proposed_overlap=int(np.intersect1d(proposed, picked).size)))
    np.save(folder / 'agreement_pc.npy', selected)
    (folder / 'agreement_geometry.json').write_text(json.dumps(dict(
        bank=bank, unit_replay=1400, geometry_sha256=digest(RECOVERY / f'{bank}_geometry.json'),
        candidate_sha256=digest(folder / 'agreement_pc.npy'), batches=trace), indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('bank', choices=['byol', 'barlow'])
    parser.add_argument('step', choices=['acquire', 'evaluate'])
    args = parser.parse_args()
    folder = HERE / ('reextracted_' + args.bank)
    folder.mkdir(exist_ok=True)
    if args.step == 'acquire':
        acquire(args.bank, folder)
        return
    sys.path.insert(0, str(RECOVERY))
    import reference_runs as stock
    class AgreementInputs(stock.Inputs):
        def order_path(self, method, case):
            assert method == 'agreement_pc'
            return folder / 'agreement_pc.npy'
    data = AgreementInputs(args.bank)
    data.out = folder
    receipt = json.loads((folder / 'agreement_geometry.json').read_text())
    assert receipt['unit_replay'] == 1400 and digest(folder/'agreement_pc.npy') == receipt['candidate_sha256']
    stock.evaluate(data, 'agreement_pc', stock.CONDITIONS)


if __name__ == '__main__':
    main()
