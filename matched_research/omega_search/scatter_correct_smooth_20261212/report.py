"""Recount per-query predictions, verify replays and calculate paired comparisons."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
P = ROOT.parent
SCATTER = P / 'within_scatter_prototypes_20261212'
BANKS = ('byol', 'simclr', 'imagenet50')
PUBLISHED = ('maxherding', 'uherding', 'probcover', 'released_uherding', 'typiclust',
             'pc_calibrated', 'npc_original', 'weighted_npc_original')
LOCAL = 'local_cs_published'
GLOBAL = 'global_cs_published'
PRIMARY = 'within_local_cs_published'
SHUFFLED = 'shuffled_local_cs_published'
OTHER = 'within_global_cs_published'
BASE = [GLOBAL, LOCAL]
PARENTS = BASE + ['global_cs_matched', 'local_cs_matched']
CS = PARENTS + [PRIMARY, SHUFFLED, OTHER]
SCREEN = (100, 400, 800, 1400)
ALL = tuple(range(100, 1401, 100))
SCOPES = {'all': ALL, 'pilot': SCREEN, 'other_ten': tuple(x for x in ALL if x not in SCREEN)}
KEY = ['bank', 'condition', 'budget', 'seed', 'annotation_sha256', 'membership_key']
COARSE = ('clean', 'symmetric', 'asymmetric', 'cifar100n')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    pending = path.with_suffix('.pending')
    if isinstance(value, pd.DataFrame):
        value.to_csv(pending, index=False, float_format='%.6f')
    elif isinstance(value, str):
        pending.write_text(value)
    else:
        pending.write_text(json.dumps(value, indent=2) + '\n')
    pending.replace(path)


def references():
    old = pd.read_csv(SCATTER / 'paired.csv')
    old = old[(old.draw == 0) & old.bank.isin(BANKS)]
    strict = old.query('reference=="strict_published"').set_index(KEY).reference_accuracy
    combined = old.query('reference=="strongest_combined"').set_index(KEY)
    archive = pd.read_csv(P / 'graph_variance_weight_20261211/accuracy.csv')
    native = archive[archive.bank.isin(BANKS) & archive.method.isin(PUBLISHED)]
    table = native.pivot(index=KEY[:-1], columns='method', values='mlp').reset_index()
    keys = native[native.method == 'maxherding'][KEY]
    table = table.merge(keys, how='inner', on=KEY[:-1], validate='one_to_one').set_index(KEY)
    assert len(table) == len(strict) == len(combined) == 406
    assert not table.isna().any().any()
    np.testing.assert_allclose(table.max(axis=1), strict.loc[table.index], atol=1e-5, rtol=0)
    diffusion = pd.concat([pd.read_csv(P / folder / bank / 'accuracy.csv')
                           for bank in BANKS for folder in ['prototype_diffusion_control_20261211',
                                                             'prototype_asymmetric_20261211/diffusion']])
    diffusion = diffusion[diffusion.draw == 0].groupby(KEY).accuracy.agg(['min', 'max'])
    np.testing.assert_allclose(diffusion['min'], diffusion['max'], atol=1e-5, rtol=0)
    table['diffusion'] = diffusion['max']
    table['earlier_combined'] = combined.reference_accuracy
    table['earlier_winner'] = combined.reference_winner
    assert not table.isna().any().any()
    return table.to_dict('index')


def collect():
    ext = references()
    pred_diffs, files, pairs, audit, targets, rows = {}, [], [], [], {}, []
    for bank in BANKS:
        truth = np.load(SCATTER / bank / 'test_truth.npy')
        targets[bank] = truth
        geometry = read(SCATTER / bank / 'geometry.json')
        assert hashlib.sha256(truth.tobytes()).hexdigest() == geometry['test_labels']
        runs = {}
        for path in sorted((ROOT / bank).glob('audit-*.json')):
            a = read(path)
            assert a['bank'] == bank and a['order'] == geometry['global_order_hash']
            assert a['annotations'] == geometry['annotation_hashes']
            assert a['code'] == sha(ROOT / 'run.py') and a['protocol'] == sha(ROOT / 'PROTOCOL.md')
            runs[a['slot']] = a
            audit.append({k: v for k, v in a.items() if k != 'annotations'})
        for path in sorted((ROOT / bank).glob('*-*.json')):
            if path.name.startswith('audit-') or not path.with_suffix('.npz').exists():
                continue
            record = read(path)
            condition, b = record['condition'], record['budget']
            assert record['bank'] == bank and record['seed'] == record['draw'] == 0
            assert record['code'] == runs[record['slot']]['code']
            assert record['test_count'] == len(truth)
            assert record['annotation_sha256'] == geometry['annotation_hashes'][condition]
            meta = {k: record[k] for k in KEY}
            key = tuple(meta.values())
            refs = ext[key].copy()
            earlier = refs.pop('earlier_winner')
            max_error = max(record['replay_error_images'].values())
            assert len(record['replay_error_images']) == (9 if b in SCREEN else 5) and max_error <= 1
            with np.load(path.with_suffix('.npz')) as bundle:
                assert sorted(bundle.files) == sorted(CS)
                hits = {k: (bundle[k] == truth).astype(np.int8) for k in bundle.files}
            for m, h in hits.items():
                np.testing.assert_allclose(100 * h.mean(), record['accuracy'][m], atol=1e-6, rtol=0)
            old = SCATTER / bank / 'cells' / path.name
            head = read(old)
            assert tuple(head[k] for k in KEY) == key and head['nu'] == record['nu']
            for m, v in record['direct'].items():
                np.testing.assert_allclose(v, head['accuracy'][m], rtol=0, atol=100/len(truth)+1e-6)
            with np.load(old.with_suffix('.npz')) as direct:
                for name in ('within_local', 'within_global', 'shuffled_local'):
                    hits[name] = (direct[name] == truth).astype(np.int8)
            pred_diffs[bank, condition, b] = {m: hits[PRIMARY] - h for m, h in hits.items() if m != PRIMARY}
            score = {**head['accuracy'], **record['accuracy'], **refs}
            rows.append(dict(**meta, **score, earlier_winner=earlier, nu=head['nu'], test_count=len(truth)))
            files.append(dict(**meta, prediction_sha256=sha(path.with_suffix('.npz')), slot=record['slot'],
                              replay_count=len(record['replay_error_images']), max_replay_image_error=max_error))
            choices = {m: [m] for m in score if m != PRIMARY}
            choices.update(best_published_cs=BASE, best_four_cs=PARENTS, best_native=PUBLISHED,
                           strongest_complete=[*PARENTS, *PUBLISHED, 'diffusion', *head['accuracy']],
                           strongest_available=[*PARENTS, 'earlier_combined', *head['accuracy']],
                           all_controls=[*PARENTS, 'earlier_combined', *head['accuracy'], SHUFFLED, OTHER])
            for ref, names in choices.items():
                winner = max(names, key=lambda m: round(score[m], 6))
                x, y = score[PRIMARY], score[winner]
                pairs.append(dict(**meta, candidate=PRIMARY, reference=ref,
                                  reference_winner=earlier if winner == 'earlier_combined' else winner,
                                  accuracy=x, reference_accuracy=y, delta_pp=round(x-y, 6)))
    return rows, pairs, files, audit, pred_diffs, targets


def summarize(pairs, pred_diffs, targets):
    d = pd.DataFrame(pairs)
    all_regimes = pd.concat([d.assign(regime=d.condition),
                             d[d.condition.str.startswith('sym')].assign(regime='symmetric'),
                             d[d.condition.str.startswith('asym')].assign(regime='asymmetric')])
    summary, intervals, gates = [], [], []
    for scope, budgets in SCOPES.items():
        group = all_regimes[all_regimes.budget.isin(budgets)]
        s = group.groupby(['bank', 'regime', 'reference']).delta_pp.agg(
            cells='size', wins=lambda v: v.gt(0).sum(), ties=lambda v: v.eq(0).sum(), mean_pp='mean').reset_index()
        s['scope'] = scope
        s['expected'] = len(budgets) * np.where(s.regime.isin(['symmetric','asymmetric']), 4, 1)
        s['complete'] = s.cells.eq(s.expected)
        summary.append(s)
        for (bank, reg), table in s[s.complete].groupby(['bank', 'regime']):
            t = table.set_index('reference')
            beat = lambda m: bool(t.loc[m].mean_pp >= .5 and t.loc[m].wins > t.loc[m].cells/2)
            improves = all(t.loc[m].mean_pp > 0 for m in (SHUFFLED, OTHER, 'within_local'))
            gates.append(dict(bank=bank, regime=reg, scope=scope, direct=beat(LOCAL), parents=beat('best_published_cs'),
                              controls=improves, advance=beat('best_published_cs') and improves,
                              strong=beat('strongest_complete') and improves))
        if scope != 'all':
            continue
        candidates = group[group.regime.isin(COARSE) & group.reference.isin([*PARENTS, SHUFFLED, OTHER, 'within_local'])]
        for (bank, reg, ref), data in candidates.groupby(['bank', 'regime', 'reference']):
            y = targets[bank]
            diffs = np.mean([pred_diffs[bank, x.condition, x.budget][ref] for x in data.itertuples()], axis=0)
            np.testing.assert_allclose(100 * diffs.mean(), data.delta_pp.mean(), atol=1e-5, rtol=0)
            var = sum((n/len(y))**2 * diffs[y == c].var(ddof=1)/n
                      for c, n in zip(*np.unique(y, return_counts=True)))
            lo, hi = (100 * (diffs.mean() + direction * 1.959964 * np.sqrt(var)) for direction in (-1, 1))
            intervals.append(dict(bank=bank, regime=reg, reference=ref, cells=len(data),
                                  mean_pp=100 * diffs.mean(), lo95_pp=lo, hi95_pp=hi))
    return pd.concat(summary), pd.DataFrame(intervals), pd.DataFrame(gates)


def main(partial):
    rows, pairs, files, audit, pred_diffs, targets = collect()
    scores = pd.DataFrame(rows)
    assert not scores.duplicated(['bank', 'condition', 'budget']).any()
    if not partial:
        assert len(scores) == 406 and len(audit) == 15
    summary, intervals, gates = summarize(pairs, pred_diffs, targets)
    print(summary[(summary.scope == 'all') & summary.regime.isin(COARSE) &
                  summary.reference.isin([LOCAL, GLOBAL, 'best_published_cs', SHUFFLED, OTHER, 'within_local',
                                           'strongest_available'])].pivot(index=['bank', 'regime','cells'],
                      columns='reference', values='mean_pp').round(3).to_string())
    for name, table in [('accuracy', scores), ('paired', pd.DataFrame(pairs)), ('summary', summary),
                        ('files', pd.DataFrame(files)), ('audit', pd.DataFrame(audit)),
                        ('intervals', intervals), ('gates', gates)]:
        save(ROOT / (name + '.csv'), table)
    result = dict(complete=len(scores) == 406, cells=len(scores), raw_recounts=7*len(scores),
                  archive_replays=sum(r['replay_count'] for r in files),
                  max_replay_image_error=max(r['max_replay_image_error'] for r in files),
                  slots=len(audit), codes=sorted(set(row['code'] for row in audit)),
                  unique_graphs_by_bank=pd.DataFrame(audit).groupby('bank')[
                      ['test_neighbors', 'graph_rows', 'graph_indices', 'graph_values']].nunique().to_dict('index'))
    print(result)
    save(ROOT / 'verification.json', result)


if __name__ == '__main__':
    args = argparse.ArgumentParser()
    args.add_argument('--partial', action='store_true')
    main(args.parse_args().partial)
