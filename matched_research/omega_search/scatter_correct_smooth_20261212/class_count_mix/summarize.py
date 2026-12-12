"""Check both endpoints, recount all arms, pair within the same fitted graph."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
sys.path.insert(0, str(BASE))
from report import (BANKS, COARSE, KEY, PUBLISHED, SCATTER, SCOPES, read, references, save, sha)

HEADS = ('local', 'global', 'within_local')
ARMS = ('direct', 'graph', 'half', 'adaptive')
CANDIDATE = 'within_local_adaptive'
CONTROLS = ('within_local_direct', 'within_local_graph', 'within_local_half',
            'global_adaptive', 'local_adaptive')
ALL = [h + '_' + m for h in HEADS for m in ARMS]


def collect(partial):
    history = references()
    pairs, cells, files, runs = [], [], [], []
    hits, labels = {}, {}
    for bank in BANKS:
        labels[bank] = truth = np.load(SCATTER/bank/'test_truth.npy')
        geometry = read(SCATTER/bank/'geometry.json')
        audits = {}
        for f in sorted((ROOT / bank).glob('audit-*.json')):
            a = read(f)
            assert a['protocol'] == sha(ROOT/'PROTOCOL.md') and a['code'] == sha(ROOT/'mix.py')
            assert a['base'] == sha(BASE/'run.py') and a['order'] == geometry['global_order_hash']
            audits[a['slot']] = a
            runs.append(a)
        for path in sorted((ROOT / bank).glob('*-*.json')):
            if path.name.startswith('audit-') or not path.with_suffix('.npz').is_file():
                continue
            data = read(path)
            b, condition, slot = data['budget'], data['condition'], data['slot']
            assert data['code'] == audits[slot]['code']
            assert data['bank'] == bank and data['annotation_sha256'] == geometry['annotation_hashes'][condition]
            assert data['test_count'] == len(truth) and data['draw'] == data['seed'] == 0
            meta = {k: data[k] for k in KEY}
            ext = history[tuple(meta.values())].copy()
            winner = ext.pop('earlier_winner')
            direct = read(SCATTER/bank/'cells'/path.name)
            assert data['classes'] == direct['number_classes'] == b-direct['nu']
            assert data['graph_weight'] == data['classes']/b
            with np.load(path.with_suffix('.npz')) as p:
                assert sorted(p.files) == sorted(ALL)
                correct = {m: (p[m] == truth).astype(np.int8) for m in ALL}
            score = {m: 100 * v.mean() for m, v in correct.items()}
            for m in ALL:
                np.testing.assert_allclose(data['accuracy'][m], score[m], atol=1e-6, rtol=0)
            if not (BASE/bank/path.name).exists() and partial:
                continue
            parent = read(BASE/bank/path.name)
            assert all(parent[k] == v == direct[k] for k, v in meta.items())
            errors = []
            for h in HEADS:
                for mode, original in [('graph', parent['accuracy'][h+'_cs_published']),
                                       ('direct', direct['accuracy'][h])]:
                    errors.append(round(abs(score[h+'_'+mode] - original) * len(truth)/100))
            assert max(errors) <= 1, (bank, condition, b, errors)
            with np.load((BASE/bank/path.name).with_suffix('.npz')) as old:
                changed = {h: int(np.count_nonzero(correct[h+'_graph'] != (old[h+'_cs_published'] == truth)))
                           for h in HEADS}
            files.append(dict(**meta, slot=slot, predictions=sha(path.with_suffix('.npz')),
                              endpoint_max_image_error=max(errors), max_graph_hit_changes=max(changed.values())))
            hits[bank, condition, b] = {m: correct[CANDIDATE] - correct[m] for m in CONTROLS}
            complete = {**ext, **direct['accuracy'], **parent['accuracy'], **score}
            for h in HEADS:
                complete[h] = score[h+'_direct']
                complete[h+'_cs_published'] = score[h+'_graph']
            cells.append(dict(**meta, classes=data['classes'], graph_weight=data['graph_weight'],
                              test_count=len(truth), **score, earlier_winner=winner))
            choices = {m: [m] for m in [*ALL, *PUBLISHED, 'diffusion', 'earlier_combined'] if m != CANDIDATE}
            # All primary endpoints and 50/50 are recomputed in this same job.
            choices['best_endpoint'] = CONTROLS[:2]
            choices['best_native'] = PUBLISHED
            choices['best_unchanged_graph'] = ['global_graph', 'local_graph']
            choices['earlier_plus_cs'] = ['earlier_combined', *direct['accuracy'], *parent['accuracy']]
            choices['strongest_complete'] = [*PUBLISHED, 'diffusion', *direct['accuracy'], *parent['accuracy']]
            choices['all_controls'] = [*choices['earlier_plus_cs'], *[m for m in ALL if m != CANDIDATE]]
            for ref, pool in choices.items():
                top = max(pool, key=lambda m: round(complete[m], 6))
                r = complete[top]
                pairs.append(dict(**meta, candidate=CANDIDATE, reference=ref,
                                  reference_winner=winner if top == 'earlier_combined' else top,
                                  accuracy=score[CANDIDATE], reference_accuracy=r, delta_pp=round(score[CANDIDATE]-r, 6)))
    return pd.DataFrame(cells), pd.DataFrame(pairs), pd.DataFrame(files), pd.DataFrame(runs), hits, labels


def summarize(pairs, hits, labels):
    combined = pd.concat([pairs.assign(regime=pairs.condition),
                          pairs[pairs.condition.str.startswith('sym')].assign(regime='symmetric'),
                          pairs[pairs.condition.str.startswith('asym')].assign(regime='asymmetric')])
    tables, intervals, gates = [], [], []
    for scope, budgets in SCOPES.items():
        g = combined[combined.budget.isin(budgets)]
        s = g.groupby(['bank', 'regime', 'reference']).delta_pp.agg(
            cells='size', wins=lambda a: a.gt(0).sum(), ties=lambda a: a.eq(0).sum(), mean_pp='mean').reset_index()
        s['scope'] = scope
        s['expected'] = len(budgets)*np.where(s.regime.isin(['symmetric','asymmetric']), 4, 1)
        s['complete'] = s.cells.eq(s.expected)
        tables.append(s)
        for (bank, reg), table in s[s.complete].groupby(['bank', 'regime']):
            t = table.set_index('reference')
            passes = lambda m: bool(t.loc[m].mean_pp >= .5 and t.loc[m].wins > t.loc[m].cells/2)
            endpoints = all(passes(m) for m in CONTROLS[:2])
            improves = all(t.loc[m].mean_pp > 0 for m in CONTROLS[2:])
            gates.append(dict(bank=bank, regime=reg, scope=scope, beats_endpoints=endpoints,
                              controls=improves, advance=endpoints and improves,
                              strong=passes('all_controls') and improves and endpoints))
        if scope != 'all':
            continue
        sub = g[g.regime.isin(COARSE) & g.reference.isin(CONTROLS)]
        for (bank, reg, ref), group in sub.groupby(['bank', 'regime', 'reference']):
            y = labels[bank]
            values = np.mean([hits[bank, r.condition, r.budget][ref] for r in group.itertuples()], axis=0)
            np.testing.assert_allclose(100 * values.mean(), group.delta_pp.mean(), atol=1.e-5, rtol=0)
            var = sum((n/len(y))**2 * values[y == c].var(ddof=1)/n
                      for c, n in zip(*np.unique(y, return_counts=True)))
            lo, hi = (100 * (values.mean()+sign*1.959964*np.sqrt(var)) for sign in (-1,1))
            intervals.append(dict(bank=bank, regime=reg, reference=ref, cells=len(group),
                                  mean_pp=100*values.mean(), lo95_pp=lo, hi95_pp=hi))
    return pd.concat(tables), pd.DataFrame(intervals), pd.DataFrame(gates)


def main(partial):
    data, pairs, files, audit, hits, labels = collect(partial)
    assert not data.duplicated(['bank', 'condition', 'budget']).any()
    if not partial:
        assert len(data) == 406 and len(audit) == 15
    summary, intervals, gates = summarize(pairs, hits, labels)
    print(summary[(summary.scope == 'all') & summary.regime.isin(COARSE) &
                  summary.reference.isin([*CONTROLS, 'all_controls', 'earlier_plus_cs'])].pivot(
                  index=['bank','regime','cells'], columns='reference', values='mean_pp').round(3).to_string())
    for name, table in [('accuracy', data), ('paired', pairs), ('summary', summary), ('files', files),
                        ('audit', audit), ('intervals', intervals), ('gates', gates)]:
        save(ROOT / (name + '.csv'), table)
    result = dict(complete=len(data) == 406, cells=len(data), raw_recounts=12*len(data),
                  endpoint_replays=6*len(data), max_endpoint_image_error=int(files.endpoint_max_image_error.max()),
                  slots=len(audit), code=sha(ROOT/'mix.py'),
                  max_graph_hit_changes=int(files.max_graph_hit_changes.max()),
                  unique_graphs_by_bank=audit.groupby('bank')[['test_neighbors', 'graph_rows', 'graph_indices',
                                                               'graph_values']].nunique().to_dict('index'))
    print(result)
    save(ROOT / 'verification.json', result)


if __name__ == '__main__':
    main('--partial' in sys.argv)
