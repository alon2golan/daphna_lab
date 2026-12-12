"""Verify released original NPC snapshots and export only their AUM-retained rows."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
P = ROOT.parents[1]
PROTO = P / 'prototype_transfer_20261211'
GRAPH = P / 'graph_variance_weight_20261211'
BANKS = ('byol', 'simclr', 'imagenet50', 'barlow', 'moco')
CASES = ('clean', 'sym20', 'sym30', 'sym40', 'sym50', 'asym20', 'asym30', 'asym40', 'asym50', 'cifar100n')
OFFICIAL = P / 'cifar_matched_npc_20261127/active_learning_with_label_noise-733651bb0943a96392895103eb2ffc4e99a7c7d1/deep-al'
HUMAN = 'fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319'


def cases(bank):
    return CASES[:-1] if bank == 'imagenet50' else CASES


def budgets(bank, condition):
    limit = 1500 if bank == 'imagenet50' and condition == 'asym50' else 2000
    return tuple(range(100, limit + 1, 100))


def member(rows, labels):
    h = hashlib.sha256()
    for x in (rows, labels):
        a = np.ascontiguousarray(x, dtype=np.int64)
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.pending')
    if isinstance(rows, dict):
        tmp.write_text(json.dumps(rows, indent=2)+'\n')
    else:
        with tmp.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    tmp.replace(path)


def cells(bank, condition):
    folder = ROOT / bank
    with (folder / 'histories.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['condition'] == condition]
    assert [int(r['budget']) for r in rows] == list(budgets(bank, condition))
    with np.load(folder / 'retained' / (condition+'.npz')) as z:
        for row in rows:
            b = row['budget']
            ids, indices, y = [z[k+b] for k in ['local_', 'rows_', 'observed_']]
            assert len(ids) == len(np.unique(ids)) == len(np.unique(indices)) == len(y) == int(row['fitted_count'])
            assert member(indices, y) == row['membership_key']
            yield row, ids, indices, y


def source():
    sys.path.insert(0, str(PROTO))
    import transfer
    assert sha(transfer.__file__) == '92ee881a1aa1f05554a4666ca63fcf0e63b681bb392d6c1a38837b6adbd5dde7'
    transfer.CASES = CASES
    return transfer


def extract(bank):
    t = source()
    assert bank in BANKS
    assert sha(OFFICIAL/'pycls/core/builders.py') == '8ab6b6e1e017747bc1531d5c966f7f4e8187940415c8f6c5ef9b207b3f2399da'
    assert sha(OFFICIAL/'tools/train_al.py') == 'feb97fcf09b88bac47bfc3d6ec2b3422c7e16017db83248000f4ed2dea016685'
    assert sha(GRAPH/'evaluate.py') == '9286d9f853fa15b75eb79875519d78ee8469046c4c3b2988b96348dd0a38f92a'
    # archive validates the complete human-aligned clean vector before taking eligible rows.
    run, src, view, eligible, annotations, labels, truth = t.archive(bank)
    assert set(annotations) == set(cases(bank))
    if bank != 'imagenet50':
        assert annotations['cifar100n'][1] == HUMAN
    report = dict(bank=bank, source=str(src), view=str(view), eligible=sha(src/'inputs/eligible.npy'),
                  features=sha(view/'train_features.npy'), test=sha(view/'test_features.npy'),
                  targets=sha(view/'test_targets.npy'), test_count=len(truth), eligible_count=len(eligible),
                  annotation_sha256={c: a[1] for c, a in annotations.items()}, source_cli={},
                  classifier='FeaturesNet(use_mlp=False), 500 epochs', validation='released NPC',
                  architecture_sha256=sha(OFFICIAL/'pycls/core/builders.py'), loader_sha256=sha(t.__file__))
    out = ROOT / bank
    (out/'retained').mkdir(parents=True, exist_ok=True)
    rows = []
    for case in cases(bank):
        target = run/case/'npc'
        cli = read(target/'config_record.json')['cli'] if bank == 'imagenet50' else read(target/'actual_cli.json')
        assert '--use_linear_model' in cli
        for flag, expected in [('--seed','0'), ('--al','npc'), ('--initial_budget_size','0'),
                               ('--budget','100'), ('--lnl','aum'), ('--max_epoch','500')]:
            assert cli[cli.index(flag)+1] == expected
        report['source_cli'][case] = cli
        pin = annotations[case][1]
        t.BUDGETS = budgets(bank, case)
        if bank == 'imagenet50' and not (target/'summary.json').exists():
            sys.path.insert(0,str(GRAPH))
            import evaluate
            evaluate.BUDGETS = t.BUDGETS
            history = evaluate.partial_image_npc(run, src, case, 'npc', eligible, labels[case])
        else:
            history = t.historical(run, src, bank, case, 'npc', eligible, labels[case], pin)
        assert tuple(history) == budgets(bank,case)
        material = {}
        for b, (ids, y, record, _) in history.items():
            assert int(record['kept']) == len(ids) == len(y) > 0
            np.testing.assert_array_equal(labels[case][ids], y)
            material.update({f'local_{b}':ids, f'rows_{b}':eligible[ids], f'observed_{b}':y})
            rows.append(dict(bank=bank, method='npc', condition=case, budget=b, seed=0,
                             membership_key=member(eligible[ids],y), annotation_sha256=pin,
                             fitted_count=len(ids), npc_linear=record['accuracy'], test_count=len(truth),
                             source_fit_sha256=record['fit_inputs_sha256'],
                             source_model_sha256=record['fitted_model_sha256'],
                             source_prediction_sha256=record['prediction_sha256']))
        dst=out/'retained'/f'{case}.npz'
        tmp=dst.with_suffix('.pending.npz')
        np.savez_compressed(tmp,**material)
        tmp.replace(dst)
        print(bank,case,len(history),flush=True)
    report['retained_sha256']={c:sha(out/'retained'/f'{c}.npz') for c in cases(bank)}
    save(out/'manifest.json',report)
    save(out/'histories.csv',rows)


if __name__ == '__main__':
    extract(sys.argv[1])
