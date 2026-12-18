"""Extend seed-zero random prefixes without changing the original Phoenix studies."""
from pathlib import Path
import sys
import tempfile
import numpy as np
from common import P, checked, read, arr, key, digest

ROOT = Path(__file__).resolve().parent
CASES = ('clean', 'cifar100n')
EXTRA = list(range(11000, 25001, 1000))
BUDGETS = list(range(100, 2001, 100)) + list(range(2500, 10001, 500)) + EXTRA


def selection(m, eligible, case, budget):
    assert case in CASES and budget in BUDGETS and len(eligible) == 45000
    ids = np.random.default_rng(0).permutation(len(eligible))[:budget]
    rows = eligible[ids]
    assert len(np.unique(rows)) == budget
    y = arr(*m['annotations'][case])[rows]
    meta = dict(bank='byol', condition=case, method='random', budget=budget, seed=0,
                draw=0, fitted_count=budget, test_count=10000, membership_key=key(rows, y),
                annotation_sha256=m['annotations'][case][1], classes_seen=len(np.unique(y)))
    if budget <= 10000:
        old = read(P/'itai_classifier_20261215/results/byol'/f'byol_{case}_random_{budget:05d}.json')
        assert all(old[k] == v for k, v in meta.items() if k != 'classes_seen')
    return ids, rows, y, meta


def panel(case):
    import transfer
    from benchmark import write
    m, eligible = checked('byol')
    ops = transfer.original(False)
    view = Path(m['view'])
    x = ops['unit'](arr(view/'train_features.npy', m['feature_sha256']))
    q = ops['unit'](arr(view/'test_features.npy', m['test_features_sha256']))
    truth = arr(view/'test_targets.npy', m['test_targets_sha256'])
    assert len(truth) == 10000
    geom = read(P/'classifier_grid_20261212/npc/byol/geometry.json')
    folder = Path(geom['origin'])
    info = read(folder/'manifest.json')
    assert info['neighbor_hash'] == geom['neighbor_hash'] == m['neighbor_hash']
    maps = {n: [arr(folder/s, info['files'][s]) for s in (n+'_train.npy', n+'_test.npy')]
            for n in ('local', 'global')}
    order = np.random.default_rng(0).permutation(len(eligible))[:25000]
    similarities = q @ x[order].T
    results = []
    for budget in BUDGETS:
        ids, _, y, meta = selection(m, eligible, case, budget)
        np.testing.assert_array_equal(ids, order[:budget])
        pred = {n: ops['predict'](u, v[:len(truth)], ids, y) for n, (u, v) in maps.items()}
        pred['one_nn'] = y[similarities[:, :budget].argmax(1)]
        results.append(dict(**meta, **{k: 100*float(np.mean(v == truth)) for k, v in pred.items()}))
        print(case, budget, results[-1]['global'])
    write(ROOT/'scores'/f'{case}.csv', results)


def mlp(m, eligible, val, rows, y, test, truth):
    from inputs import a, membership, training
    cfg = a.configuration(epochs=300)
    cfg.merge_from_file(str(Path(m['source'])/'inputs/config.yaml'))
    assert cfg.OPTIM.MAX_EPOCH == 300 and cfg.RNG_SEED == 0
    raw = arr(m['train'], m['raw_hash'])
    clean_val = arr(*m['annotations']['clean'])[val]
    others = eligible[~np.isin(eligible, rows)]
    q = np.full((len(raw), 100), .01, dtype=np.float32)
    w = np.ones(len(raw), dtype=np.float32)
    group = membership.make(q, w, np.zeros(len(raw), bool), rows, y, others, 'observed_ce')
    np.testing.assert_array_equal(group['indices'], rows)
    np.testing.assert_array_equal(group['labels'][rows], y)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)/'fit'
        model, report = training.fit(raw, 100, group, q, w, val, clean_val, test, cfg, out, device='cuda')
        pred = a.predict(model, a.unit_features(test), 'cuda', batch_size=cfg.TRAIN.BATCH_SIZE)
        assert report['epochs'] == 300 and report['validation_count'] == len(val)
        assert not report['training_has_unrevealed_or_test_labels'] and pred.shape == truth.shape
        return dict(correct=int((pred == truth).sum()), epoch=int(report['best_epoch']),
                    model_sha=digest(out/'best.pt'), epochs=300)


def main(kind, index):
    case = CASES[index % 2]
    if kind == 'panel':
        return panel(case)
    import torch
    from inputs import config, write_json
    torch.set_num_threads(1)
    # Run endpoints early, then fill the interior.
    grid = EXTRA if kind == 'itai' else BUDGETS
    budget = ([grid[-1]] + grid[:-1])[index // 2]
    path = ROOT/'scores'/kind/f'{case}_{budget}.json'
    if path.exists():
        return
    print(kind, case, budget)
    m, eligible = checked('byol')
    ids, rows, y, meta = selection(m, eligible, case, budget)
    if kind == 'itai':
        import run_cells
        study = run_cells.Study('byol')
        np.testing.assert_array_equal(study.el[ids], rows)
        np.testing.assert_array_equal(study.targets[case][rows], y)
        run_cells.output = lambda cell: path
        return study.run(('byol', case, 'random', budget), (rows, y, meta['membership_key']))
    val = np.load(Path(m['source'])/'inputs/partitions/validation_indices.npy')
    np.testing.assert_array_equal(np.sort(np.r_[eligible, val]), np.arange(50000))
    truth = arr(Path(m['view'])/'test_targets.npy', m['test_targets_sha256'])
    assert len(truth) == 10000
    if kind == 'mlp':
        config('byol')  # verify training module pins
        test = arr(Path(m['view'])/'test_features.npy', m['test_features_sha256'])
        report = mlp(m, eligible, val, rows, y, test, truth)
    elif kind == 'supervised':
        from supervised import fit
        report = fit(rows, y, val, arr(*m['annotations']['clean']), truth)
    else:
        raise ValueError(kind)
    result = dict(**meta, **report, **{kind: report['correct']/100})
    write_json(path, result)
    print(result)


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]))
