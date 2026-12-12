"""Same AUM-retained ordered prefixes and labels for every classifier at every budget."""
from pathlib import Path
import csv
import hashlib
import sys
import numpy as np
from npc_data import ROOT, P, PROTO, GRAPH, cases, cells, read, save, sha, source


def first_five(similarity):
    """Largest five by cosine, breaking equal cosine by earlier retained position."""
    count = min(5, similarity.shape[1])
    costs = -similarity
    chosen = np.argpartition(costs, count-1, axis=1)[:, :count]
    selected = np.take_along_axis(costs, chosen, axis=1)
    cut = selected.max(axis=1, keepdims=True)
    boundary = np.flatnonzero((costs == cut).sum(axis=1) > (selected == cut).sum(axis=1))
    for i in boundary:
        chosen[i] = np.argsort(costs[i], kind='stable')[:count]
    selected = np.take_along_axis(costs, chosen, axis=1)
    order = np.lexsort((chosen, selected), axis=1)
    return np.take_along_axis(chosen, order, axis=1)


def plurality(ordered_labels):
    counts = (ordered_labels[:, :, None] == ordered_labels[:, None, :]).sum(axis=2)
    return ordered_labels[np.arange(len(ordered_labels)), counts.argmax(axis=1)]


def selfcheck():
    arr = np.array([[.4,.3,.3,.7,.3,.3,.3],[.3,.2,.1,.7,.9,.5,.6]])
    np.testing.assert_array_equal(first_five(arr), np.argsort(-arr, axis=1, kind='stable')[:, :5])
    votes = np.array([[5,9,3,3,9],[2,3,4,5,6],[1,2,2,2,1],[7,8,9,8,7]])
    np.testing.assert_array_equal(plurality(votes), [9,2,2,7])


def feature_banks(bank, raw, test, frozen, t):
    if bank in ('byol','simclr','imagenet50'):
        folder = (P/'prototype_maxherding_20261211'/bank/'geometry' if bank == 'imagenet50' else
                  PROTO/'confirmation'/bank/'geometry')
        meta = read(folder/'manifest.json')
        for name, pin in meta['files'].items():
            assert sha(folder/name) == pin
        assert meta['neighbor_hash'] == read(PROTO/bank/'audit.json')['raw_neighbor_order_sha256']
        banks = {name: tuple(np.load(folder/f'{name}_{suffix}.npy', mmap_mode='r')
                              for suffix in ('train','test')) for name in ('local','global')}
        audit = dict(geometry_manifest=sha(folder/'manifest.json'), neighbor_hash=meta['neighbor_hash'],
                     origin=str(folder), frozen_sources=t.PINS)
    else:
        near = t.neighbors(raw)
        banks = frozen['feature_banks'](raw,test,near)
        audit = dict(geometry_manifest=None, neighbor_hash=hashlib.sha256(near.astype('<i4').tobytes()).hexdigest(),
                     origin='Exact 13-neighbor routine on verified eligible features', frozen_sources=t.PINS)
        np.save(ROOT/bank/'neighbors.npy', near, allow_pickle=False)
    return banks, audit


def run(bank):
    selfcheck()
    t = source()
    frozen = t.original(False)
    folder = ROOT/bank
    meta = read(folder/'manifest.json')
    view = Path(meta['view'])
    raw, test, truth = [np.load(view/n, mmap_mode='r') for n in ['train_features.npy','test_features.npy','test_targets.npy']]
    for name, pin in [('train_features.npy','features'),('test_features.npy','test'),('test_targets.npy','targets')]:
        assert sha(view/name) == meta[pin]
    z, query = frozen['unit'](raw), frozen['unit'](test)
    banks, geometry = feature_banks(bank, raw, test, frozen, t)
    save(folder/'geometry.json', geometry)
    acc = lambda p: 100 * float(np.mean(p == truth))
    stats = []
    for case in cases(bank):
        assert sha(folder/'retained'/f'{case}.npz') == meta['retained_sha256'][case]
        preds = {}
        for row, ids, _, y in cells(bank, case):
            centers = z[ids]
            votes = np.concatenate([y[first_five(block @ centers.T)] for block in np.array_split(query,5)])
            outputs = dict(one_nn=votes[:,0], five_nn=plurality(votes))
            if int(row['budget']) in (100,1400,2000):
                np.testing.assert_array_equal(outputs['one_nn'], frozen['classify'](query, centers, y))
                sample = np.linspace(0,len(query)-1,100, dtype=int)
                test_vote = query[sample] @ centers.T
                brute = y[np.argsort(-test_vote,axis=1,kind='stable')[:,:5]]
                # Very close cosines can change with the GEMM shape. Audit ranking on the identical scores.
                np.testing.assert_array_equal(y[first_five(test_vote)], brute)
                np.testing.assert_array_equal(plurality(brute), np.array([max(v,key=list(v).count) for v in brute]))
            for method in ('local','global'):
                train, heldout = banks[method]
                assert len(train) == len(raw)
                outputs[method] = frozen['predict'](train, heldout[:len(truth)], ids, y)
            points = {name:acc(a) for name,a in outputs.items()}
            assert all(len(a)==len(truth) and np.isin(a,y).all() for a in outputs.values())
            preds.update({name+'_'+row['budget']: v.astype(np.int16) for name,v in outputs.items()})
            scores = dict(**row, **points, available_nn=points['five_nn'], k_available=min(len(y),5))
            if len(y) < 5:
                scores['five_nn'] = ''  # No 5-NN result when the original AUM filter kept fewer than five.
            stats.append(scores)
        path=folder/'predictions'/f'{case}.npz'
        path.parent.mkdir(exist_ok=True)
        tmp=path.with_suffix('.pending.npz')
        np.savez_compressed(tmp,**preds)
        tmp.replace(path)
        save(folder/'readouts.csv',stats)
        print(bank, case, len(stats),flush=True)


if __name__=='__main__':
    run(sys.argv[1])
