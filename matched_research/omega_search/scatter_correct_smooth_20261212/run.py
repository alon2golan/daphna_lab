"""One controlled covariance swap in the archived MaxHerding + C&S study."""
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from scipy.linalg import eigh
import torch

ROOT = Path(__file__).resolve().parent
P = ROOT.parent
PRIOR = P / 'prototype_prior_diffusion_20261212'
SCATTER = P / 'within_scatter_prototypes_20261212'
sys.path[:0] = [str(PRIOR), str(SCATTER)]
import original as cs
from prior import extend, prototype_probabilities
from bank_io import digest
from scatter import blend, fractional, selfcheck, trace_unit, within

GROUPS = [('clean', 'cifar100n'), ('sym20', 'sym30'), ('sym40', 'sym50'),
          ('asym20', 'asym30'), ('asym40', 'asym50')]
BUDGETS = (*cs.BUDGETS, *(x for x in range(100, 1401, 100) if x not in cs.BUDGETS))


def save(path, result):
    pending = path.with_suffix('.pending')
    pending.write_text(json.dumps(result, indent=2) + '\n')
    pending.replace(path)


def transformed(cov, global_cov, mu, raw_unit, test_unit, ids, dev, check=False):
    """Same fractional() transform in double precision, dense product on GPU."""
    eig, vec = eigh(cov, driver='evd', check_finite=False)
    weights = np.maximum(eig, eig.mean() * 1e-6) ** (-.25)
    gain = np.sqrt(np.trace(global_cov) /
                   np.sum((vec * (global_cov @ vec)).sum(0) * weights**2))
    linear = torch.from_numpy((vec * weights) @ vec.T).to(dev)
    center = torch.from_numpy(mu).to(dev)

    def apply(x):
        out = np.empty(x.shape, dtype=np.float32)
        for lo in range(0, len(x), 8192):
            block = torch.as_tensor(x[lo:lo+8192], device=dev, dtype=torch.float64)
            f = (((block - center) @ linear) * float(gain) + center).float() - center
            out[lo:lo+len(block)] = torch.nn.functional.normalize(f, dim=1).float().cpu().numpy()
        return out

    train, test = apply(raw_unit), apply(test_unit)
    if check:
        xs, ts = fractional(cov, global_cov, mu, raw_unit[ids], test_unit[:80])
        np.testing.assert_allclose(train[ids], xs, atol=2e-7, rtol=0)
        np.testing.assert_allclose(test[:80], ts, atol=2e-7, rtol=0)
    return train, test


def check_archive(row, key, annot, count):
    assert row['membership_key'] == key
    assert row['annotation_sha256'] == annot
    assert int(row['test_count']) == count and int(row['seed']) == 0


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
    stored, geometry_pin = cs.bank_geometry(bank)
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
    assert digest(local) == geom['local_matrix']
    assert digest(global_cov) == geom['global_matrix']
    np.testing.assert_allclose(mu, z.mean(0, dtype=np.float64), rtol=0, atol=1e-10)
    priors = {'global': trace_unit(global_cov), 'local': trace_unit(local)}
    with (PRIOR / 'original' / bank / 'accuracy.csv').open() as f:
        replay = {(r['condition'], int(r['budget'])): r for r in csv.DictReader(f)}
    _, sym, col, test_ids, test_weights = cs.tensors(raw, test, dev)
    correct_smooth = cs.authors()
    hashes = dict(bank=bank, slot=slot, geometry_manifest=geometry_pin,
                  source_geometry=cs.t.sha(SCATTER / bank / 'geometry.json'),
                  test_neighbors=digest(test_ids.cpu().numpy()),
                  graph_indices=digest(sym.col_indices().cpu().numpy()),
                  graph_rows=digest(sym.crow_indices().cpu().numpy()),
                  graph_values=digest(sym.values().cpu().numpy()),
                  order=geom['global_order_hash'], annotations=pins,
                  gpu=torch.cuda.get_device_name(), code=cs.t.sha(Path(__file__)),
                  protocol=cs.t.sha(ROOT / 'PROTOCOL.md'))
    save(target / f'audit-{slot}.json', hashes)
    print(bank, slot, 'ready', flush=True)
    for budget in BUDGETS:
        for condition in GROUPS[slot]:
            if condition not in labels:
                assert bank == 'imagenet50' and condition == 'cifar100n'
                continue
            dest = target / f'{condition}-{budget}.json'
            if dest.exists():
                assert cs.t.read(dest)['code'] == hashes['code']
                continue
            ids = order[:budget]
            observed = labels[condition][ids]
            classes, inv, n = np.unique(observed, return_inverse=True, return_counts=True)
            key = cs.membership(eligible[ids], observed)
            head = cs.t.read(SCATTER / bank / 'cells' / dest.name)
            check_archive(head, key, pins[condition], len(truth))
            archived = replay.get((condition, budget))
            if budget in cs.BUDGETS:
                check_archive(archived, key, pins[condition], len(truth))
            y = torch.zeros((len(raw), 1), dtype=torch.long)
            y[torch.from_numpy(ids), 0] = torch.from_numpy(inv)
            split = dict(train=torch.from_numpy(ids), valid=torch.empty(0, dtype=torch.long),
                         test=torch.empty(0, dtype=torch.long))
            _, _, _, supervised, nu = within(z[ids], observed)
            permuted = np.random.default_rng(2026121215).permutation(observed)
            _, _, _, shuffled, shuffle_nu = within(z[ids], permuted)
            assert shuffle_nu == nu == head['nu']
            direct, score, replay_errors = {}, {}, {}
            predictions = {}
            for name, parent, update in [('global', 'global', None), ('local', 'local', None),
                                         ('within_local', 'local', supervised),
                                         ('within_global', 'global', supervised),
                                         ('shuffled_local', 'local', shuffled)]:
                if update is None:
                    train, query = stored[parent]
                else:
                    train, query = transformed(blend(priors[parent], update, nu), global_cov, mu,
                                               z, ts, ids, dev, check=budget == 100)
                base, _, pred = prototype_probabilities(train, query, ids, n, inv)
                del train, query
                direct[name] = 100 * float(np.mean(classes[pred] == truth))
                target_pct = float(head['accuracy'][name])
                err = round(abs(direct[name] - target_pct) * len(truth) / 100)
                assert err <= 1, (bank, condition, budget, name, direct[name], target_pct)
                replay_errors[name] = err
                configs = [('published', col, .87, .81, 50)]
                if name == parent:
                    configs.append(('matched', sym, .99, .99, 20))
                for config, adj, a1, a2, steps in configs:
                    _, smooth = correct_smooth(SimpleNamespace(y=y), base, split,
                                               adj, a1, steps, sym, a2, steps,
                                               train_only=True, device=dev, display=False)
                    p = extend(smooth.to(dev), test_ids, test_weights)
                    assert torch.isfinite(p).all()
                    method = name + '_cs_' + config
                    guess = classes[p.argmax(1).cpu().numpy()]
                    predictions[method] = guess.astype(np.int16)
                    score[method] = 100 * float(np.mean(guess == truth))
                    if archived and name == parent:
                        target_pct = float(archived[method])
                        err = round(abs(score[method] - target_pct) * len(truth) / 100)
                        assert err <= 1, (bank, condition, budget, method, score[method], target_pct)
                        replay_errors[method] = err
            row = dict(bank=bank, condition=condition, budget=budget, seed=0, draw=0,
                       membership_key=key, annotation_sha256=pins[condition], test_count=len(truth),
                       slot=slot, code=hashes['code'], nu=nu, direct=direct, accuracy=score,
                       replay_error_images=replay_errors)
            pending = dest.with_suffix('.pending.npz')
            np.savez_compressed(pending, **predictions)
            pending.replace(dest.with_suffix('.npz'))
            save(dest, row)
            print(bank, condition, budget, round(score['within_local_cs_published'], 3),
                  round(score['local_cs_published'], 3), round(score['global_cs_published'], 3), flush=True)


if __name__ == '__main__':
    run(sys.argv[1], int(sys.argv[2]))
