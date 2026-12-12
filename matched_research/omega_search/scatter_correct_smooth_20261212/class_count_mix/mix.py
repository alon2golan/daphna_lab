"""Freeze all fit steps and change only the final query probability."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from run import (BUDGETS, GROUPS, SCATTER, blend, check_archive, cs, digest, extend,
                 prototype_probabilities, save, selfcheck, trace_unit, transformed, within)


def combine(direct, graph, budget, classes):
    assert 0 < classes <= budget
    return ((budget - classes) * direct + classes * graph) / budget


@torch.inference_mode()
def run(bank, slot):
    torch.backends.cuda.matmul.allow_tf32 = False
    assert selfcheck()
    dev = torch.device('cuda')
    target = ROOT / bank
    target.mkdir(exist_ok=True)
    cs.t.CASES = cs.CASES
    raw, test, samples, eligible, order, labels, pins = cs.native_archive(bank)
    truth = samples['official_test'][1]
    assert len(order) == len(np.unique(order)) == 1400
    assert set(labels) == set(cs.CASES[:-1] if bank == 'imagenet50' else cs.CASES)
    stored, pin = cs.bank_geometry(bank)
    geom = cs.t.read(SCATTER / bank / 'geometry.json')
    assert geom['annotation_hashes'] == pins
    for field, values in [('train_hash', raw), ('test_hash', test), ('test_labels', truth),
                          ('global_order_hash', eligible[order].astype('<i8')),
                          ('eligibility_hash', eligible.astype('<i8'))]:
        assert digest(values) == geom[field]
    z = cs.t.original(False)['unit'](raw)
    cache = SCATTER / bank / 'cache'
    np.testing.assert_array_equal(z[order], np.load(cache / 'z_order.npy'))
    ts = np.load(cache / 'test_unit.npy')
    np.testing.assert_array_equal(ts, cs.t.original(False)['unit'](test))
    with np.load(cache / 'cov.npz') as cov:
        local, global_cov, mu = cov['local_cov'], cov['global_cov'], cov['mu']
    assert digest(local) == geom['local_matrix'] and digest(global_cov) == geom['global_matrix']
    np.testing.assert_allclose(mu, z.mean(0, dtype=np.float64), rtol=0, atol=1e-10)
    local = trace_unit(local)
    _, sym, col, test_ids, test_weights = cs.tensors(raw, test, dev)
    correct_smooth = cs.authors()
    audit = dict(bank=bank, slot=slot, geometry_manifest=pin, order=geom['global_order_hash'],
                 test_neighbors=digest(test_ids.cpu().numpy()), graph_indices=digest(sym.col_indices().cpu().numpy()),
                 graph_rows=digest(sym.crow_indices().cpu().numpy()), graph_values=digest(sym.values().cpu().numpy()),
                 gpu=torch.cuda.get_device_name(), code=cs.t.sha(Path(__file__)),
                 base=cs.t.sha(ROOT.parent/'run.py'), protocol=cs.t.sha(ROOT/'PROTOCOL.md'))
    save(target / f'audit-{slot}.json', audit)
    for b in BUDGETS:
        for condition in GROUPS[slot]:
            if condition not in labels:
                assert bank == 'imagenet50' and condition == 'cifar100n'
                continue
            dest = target / f'{condition}-{b}.json'
            if dest.exists():
                assert cs.t.read(dest)['code'] == audit['code']
                continue
            ids = order[:b]
            observed = labels[condition][ids]
            classes, inv, counts = np.unique(observed, return_inverse=True, return_counts=True)
            k = len(classes)
            key = cs.membership(eligible[ids], observed)
            head = cs.t.read(SCATTER / bank / 'cells' / dest.name)
            check_archive(head, key, pins[condition], len(truth))
            y = torch.zeros((len(raw), 1), dtype=torch.long)
            y[torch.from_numpy(ids), 0] = torch.from_numpy(inv)
            split = dict(train=torch.from_numpy(ids), valid=torch.empty(0, dtype=torch.long),
                         test=torch.empty(0, dtype=torch.long))
            _, _, _, scatter, nu = within(z[ids], observed)
            assert nu == head['nu'] == b - k
            predictions, accuracy = {}, {}
            for name in ('local', 'global', 'within_local'):
                if name == 'within_local' and scatter is not None:
                    train, query = transformed(blend(local, scatter, nu), global_cov, mu, z, ts,
                                               ids, dev, check=b == 100)
                else:
                    train, query = stored['local' if name == 'within_local' else name]
                base, direct, _ = prototype_probabilities(train, query, ids, counts, inv)
                del train, query
                _, smooth = correct_smooth(SimpleNamespace(y=y), base, split, col, .87, 50, sym, .81, 50,
                                           train_only=True, device=dev, display=False)
                graph = extend(smooth.to(dev), test_ids, test_weights).cpu()
                for p in (direct, graph):
                    assert p.shape == (len(truth), k) and p.min().item() >= 0
                    torch.testing.assert_close(p.sum(1), torch.ones(len(truth)), rtol=0, atol=2e-6)
                for method, p in [('direct', direct), ('graph', graph), ('half', .5*(direct+graph)),
                                  ('adaptive', combine(direct, graph, b, k))]:
                    method = name + '_' + method
                    pred = classes[p.argmax(1).numpy()]
                    predictions[method] = pred.astype(np.int16)
                    accuracy[method] = 100 * float(np.mean(pred == truth))
                assert abs(accuracy[name+'_direct'] - head['accuracy'][name]) < 100/len(truth)+1e-6
            row = dict(bank=bank, condition=condition, budget=b, seed=0, draw=0, membership_key=key,
                       annotation_sha256=pins[condition], test_count=len(truth), slot=slot,
                       code=audit['code'], classes=k, graph_weight=k/b, accuracy=accuracy)
            pending = dest.with_suffix('.pending.npz')
            np.savez_compressed(pending, **predictions)
            pending.replace(dest.with_suffix('.npz'))
            save(dest, row)
            print(bank, condition, b, k, *(round(accuracy['within_local_'+m], 3)
                  for m in ('adaptive', 'direct', 'graph', 'half')), flush=True)


if __name__ == '__main__':
    run(sys.argv[1], int(sys.argv[2]))
