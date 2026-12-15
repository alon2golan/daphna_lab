"""Phoenix worker. Resume verified released U-Herding histories and fit the archived MLP."""
from pathlib import Path
import csv
import hashlib
import inspect
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
P = ROOT.parent
METHOD = 'released_uherding'
BUDGETS = tuple(range(100, 2001, 100))


def engine():
    src = P/'graph_variance_weight_20261211/evaluate.py'
    assert hashlib.sha256(src.read_bytes()).hexdigest() == '9286d9f853fa15b75eb79875519d78ee8469046c4c3b2988b96348dd0a38f92a'
    # Restore the input-length assertion to 2,000, the length the original fit supports.
    text = src.read_text().replace('1400', '2000')
    ns = dict(__name__='cov_native', __file__=str(src))
    exec(compile(text, str(src), 'exec'), ns)
    ns.update(ROOT=ROOT, BUDGETS=BUDGETS, CHECK=(400, 800, 1400, 2000))
    return ns


def released(bank, case, t):
    import controls
    assert t.sha(controls.__file__) == '7b2b33b2c57361d8e997905e35cf7e47acfe8e095e86dfa31a16abf94744ebd3'
    assert t.sha(t.__file__) == '92ee881a1aa1f05554a4666ca63fcf0e63b681bb392d6c1a38837b6adbd5dde7'
    controls.ROOT = ROOT
    controls.BUDGETS = BUDGETS
    if bank in ('simclr', 'imagenet50'):
        source = P/('graph_variance_weight_20261211/released_controls' if case.startswith('asym')
                    else 'prototype_paper_controls_20261211')/bank/'rounds'/case
        special = bank == 'imagenet50' and case == 'clean'
        for b in BUDGETS[:14]:
            start = P/'released_u_imagenet_20261211/rounds' if special else source
            f = start/f'{b:04d}'/'history.npz'
            dest = ROOT/bank/'rounds'/case/f'{b:04d}'/'history.npz'
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                if special:
                    with np.load(f) as h:
                        controls.save(dest, previous=h['previous'], q=h['picked'], can=h['candidate'],
                                      y=h['answers'], bandwidth=h['bandwidth'], temperature=h['temperature'])
                else:
                    dest.symlink_to(f)
    # Disable only the old shortcut that returns a 1,400-label ImageNet50 clean order.
    src = inspect.getsource(controls.released)
    assert src.count('if bank=="imagenet50" and c=="clean":') == 1
    src = src.replace('if bank=="imagenet50" and c=="clean":', 'if False:')
    exec(compile(src, controls.__file__, 'exec'), controls.__dict__)
    controls.released(bank, case)


def run(bank, case, method, stage):
    ns = engine()
    t = ns['t']
    _, src, view, eligible, ann, obs, truth = t.archive(bank)
    assert set(ann) == set(ns['cases'](bank))
    if method == METHOD:
        released(bank, case, t)
    base = ROOT/bank
    audit = dict(source=str(src), test_count=len(truth), eligible_sha256=t.sha(src/'inputs/eligible.npy'),
                 annotations={c:[str(v), h] for c,(v,h) in ann.items()})
    out = base/'evaluation_manifest.json'
    temp = base/f'.{method}_{case}.tmp'
    temp.write_text(json.dumps(audit, indent=2))
    temp.replace(out)
    order = base/'orders'/case/f'{method}.npz'
    with np.load(order) as h:
        local, rows, known = h['local'], h['rows'], h['known']
    assert len(rows) == len(np.unique(rows)) == 2000 and local.min() >= 0 and local.max() < len(eligible)
    np.testing.assert_array_equal(eligible[local], rows)
    np.testing.assert_array_equal(obs[case][local], known)
    link = base/'evaluation/orders'/case/order.name
    link.parent.mkdir(parents=True, exist_ok=True)
    if not link.exists():
        link.symlink_to(order)
    assert link.resolve() == order
    from native import worker
    x = worker.a.unit_features(np.load(view/'train_features.npy', mmap_mode='r')[local])
    scores = worker.a.unit_features(np.load(view/'test_features.npy')) @ x.T
    out = base/'nearest'/f'{case}_{method}.csv'
    out.parent.mkdir(exist_ok=True)
    metrics = []
    for b in BUDGETS:
        key = ns['membership'](rows[:b], known[:b])
        metrics.append(dict(bank=bank, method=method, condition=case, seed=0, budget=b,
                            annotation_sha256=ann[case][1], membership_key=key,
                            one_nn=100*np.mean(known[scores[:, :b].argmax(1)] == truth)))
    if bank in ('simclr','imagenet50') and method == METHOD:
        prev = {int(r['budget']): r['membership_key'] for r in csv.DictReader((ROOT/'archive_native.csv').open())
                if r['bank']==bank and r['condition']==case and r['method']==METHOD}
        assert all(row['membership_key']==prev[row['budget']] for row in metrics[:14])
    ns['write_csv'](out, metrics)
    print('Verified annotations and orders', bank, method, case, flush=True)
    ns['fit'](bank, method, case, stage)


if __name__ == '__main__':
    rows = (ROOT/sys.argv[1]).read_text().splitlines()
    run(*rows[int(sys.argv[2])].split())
