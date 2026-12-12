"""Publish the registered primary outcomes and clearly separated sensitivity analyses."""
from pathlib import Path

import pandas as pd
from report import (COARSE, GLOBAL, KEY, LOCAL, OTHER, PARENTS, PUBLISHED,
                    ROOT, SCOPES, SHUFFLED, read, save)

MIX = ROOT/'class_count_mix'
NAMES = {'byol':'CIFAR-100 BYOL', 'simclr':'CIFAR-100 SimCLR', 'imagenet50':'ImageNet50'}
REGIME = {'clean':'Clean', 'symmetric':'Symmetric', 'asymmetric':'Asymmetric', 'cifar100n':'CIFAR-100N'}


def rows(frame, refs, panel='all'):
    records = []
    for bank in NAMES:
        for regime in COARSE:
            section = frame[(frame.bank == bank) & (frame.regime == regime) & (frame.scope == panel)]
            if regime == 'cifar100n' and bank == 'imagenet50':
                assert section.empty
                continue
            values = []
            for ref in refs:
                found = section[section.reference.eq(ref)]
                assert len(found) == 1 and found.complete.iloc[0]
                item = found.iloc[0]
                precision = 3 if abs(item.mean_pp) < .005 else 2
                values.append(f'{item.wins}/{item.cells}, {item.mean_pp:+.{precision}f}')
            records.append('| ' + ' | '.join([NAMES[bank], REGIME[regime], *values]) + ' |')
    return records


def comparisons():
    x = pd.read_csv(ROOT/'accuracy.csv').set_index(KEY)
    y = pd.read_csv(MIX/'accuracy.csv').set_index(KEY)
    assert len(x) == len(y) == len(x.index.intersection(y.index)) == 406
    out = []
    under = x[[*PARENTS, 'earlier_combined']].max(axis=1)
    for head, refs in {
        'within_local_half': {
            'within_local_direct': y.within_local_direct, 'within_local_graph': y.within_local_graph,
            'within_local_adaptive': y.within_local_adaptive, 'local_half': y.local_half, 'global_half': y.global_half,
            'best_native': x[list(PUBLISHED)].max(axis=1), 'earlier_combined': x.earlier_combined,
            'earlier_plus_expanded_cs': under, 'within_global': x.within_global},
        'within_local_direct': {
            'earlier_plus_expanded_cs': under, 'earlier_combined': x.earlier_combined,
            'local_direct': y.local_direct, 'global_direct': y.global_direct, 'within_global': x.within_global},
        'within_global_cs_published': {
            GLOBAL: x[GLOBAL], 'within_global': x.within_global, 'earlier_plus_expanded_cs': under},
    }.items():
        scores = x[head] if head in x else y[head]
        for ref, values in refs.items():
            diff = (scores-values).round(6).rename('delta_pp').reset_index()
            diff['candidate'], diff['reference'] = head, ref
            out.append(diff)
    d = pd.concat(out, ignore_index=True)
    assert not d.delta_pp.isna().any()
    data = pd.concat([d.assign(regime=d.condition),
                      d[d.condition.str.startswith('sym')].assign(regime='symmetric'),
                      d[d.condition.str.startswith('asym')].assign(regime='asymmetric')])
    frames = []
    for scope, budgets in SCOPES.items():
        g = data[data.budget.isin(budgets)]
        t = g.groupby(['candidate', 'bank', 'regime', 'reference']).delta_pp.agg(
            cells='size', wins=lambda a: a.gt(0).sum(), ties=lambda a: a.eq(0).sum(), mean_pp='mean').reset_index()
        t['complete'] = t.cells.eq(len(budgets)*(1+3*t.regime.isin(['symmetric', 'asymmetric'])))
        assert t.complete.all()
        t['scope'] = scope
        frames.append(t)
    result = pd.concat(frames)
    save(MIX/'sensitivity.csv', result)
    return result


def write():
    a, b = (read(folder/'verification.json') for folder in (ROOT, MIX))
    assert a['complete'] and b['complete']
    first, second = (pd.read_csv(folder/'summary.csv') for folder in (ROOT, MIX))
    cs_gate, mix_gate = (pd.read_csv(folder/'gates.csv') for folder in (ROOT, MIX))
    cs_count = int(cs_gate.loc[cs_gate.scope.eq('all'), 'advance'].sum())
    mix_count = int(mix_gate.loc[mix_gate.scope.eq('all'), 'advance'].sum())
    endpoint_files = pd.read_csv(MIX/'files.csv')
    changed = endpoint_files[endpoint_files.endpoint_max_image_error.gt(0)]
    drift = ', '.join(f'{r.bank} {r.condition} at {r.budget}' for r in changed.itertuples())
    sensitive = comparisons()
    common = ('Each entry gives strict wins over paired cells and the mean test accuracy difference in percentage points. '
              'Each bank has 14 nested budgets from 100 to 1,400 labels, one original annotation draw, and a fixed clean test set. '
              'Each synthetic family pools four separately reported rates (20, 30, 40 and 50%). '
              'CIFAR-100N uses fixed official human labels on the same features. '
              'The eight native pipelines are MaxHerding, U-Herding, released U-Herding, ProbCover, calibrated ProbCover, '
              'TypiClust and both original NPC pipeline variants. These use their own label histories and classifiers. '
              'The controlled comparisons within a job use one MaxHerding history and graph for every arm.')
    links = ('[Per-budget accuracies](accuracy.csv) · [Paired differences](paired.csv) · '
             '[All rates and budget windows](summary.csv) · [Fixed-history test-image intervals](intervals.csv) · '
             '[Decision checks](gates.csv) · [Replay verification](verification.json)')
    detail = ('The 95% intervals average each test image’s paired correctness changes across all included budgets and rates '
              'before estimating a class-stratified standard error across test images. They condition on one label history. '
              'They do not quantify uncertainty across new acquisitions or label-noise draws.')
    common_check = ('The same graph and extension weights are shared by every method in a cell. '
                    'Across separate jobs GPU models can resolve near-equal cosine values differently. '
                    'The [graph hashes](audit.csv) make those differences visible. '
                    'The strongest comparison is a per-cell maximum for context, so its identity can vary by budget.')
    docs = [
        '# Supervised local covariance in Correct & Smooth', '',
        'The update helps against ordinary local prototypes on clean data. It trails the stronger global-prototype '
        'parent on both CIFAR banks and gains only 0.13 percentage points on ImageNet50. '
        'The direct supervised prototype outperforms the graph extension on all three banks on average.', '',
        '[Design and formula](PROTOCOL.md) · [Follow-up with a direct test prediction](class_count_mix/RESULTS.md)', '',
        '## Fixed MaxHerding labels and graph', '',
        '| Feature bank | Labels | vs local C&S | vs global C&S | vs best of the two | vs supervised global C&S | vs shuffled C&S | vs direct supervised local |',
        '|---|---|---:|---:|---:|---:|---:|---:|',
        *rows(first, [LOCAL, GLOBAL, 'best_published_cs', OTHER, SHUFFLED, 'within_local']), '',
        common, '', '## Wider comparisons', '',
        '| Feature bank | Labels | vs best of four C&S parents | vs diffusion | vs best of eight native | vs strongest complete |',
        '|---|---|---:|---:|---:|---:|',
        *rows(first, ['best_four_cs', 'diffusion', 'best_native', 'strongest_complete']), '',
        'Both parent heads use the released autoscale implementation with 0.87/0.81 and 50 steps per stage. '
        'The additional two parents use symmetric 0.99/0.99 with 20 steps. The complete panel also includes '
        'the native pipelines, diffusion, local and global and supervised prototype classifiers, the permuted '
        'scatter control, SimpleShot, Ledoit–Wolf LDA and ridge RDA.', '',
        f'The full-budget advancement rule passes in {cs_count} '
        'bank and condition combinations, counting individual rates and pooled families separately. '
        f'Recounted {a["raw_recounts"]:,} prediction vectors from {a["cells"]} cells. '
        + (f'All {a["archive_replays"]:,} archived accuracies reproduced exactly.' if a['max_replay_image_error'] == 0
           else f'{a["archive_replays"]:,} archived accuracies reproduced within one test image.'), '',
        common_check, '', detail, '', links, '',
        '## Reproduction', '',
        'On Phoenix, place this directory alongside the pinned parent studies, preserving their feature banks, caches, '
        'labels and authors’ source. Run `bash submit.sh`, then `bash class_count_mix/submit.sh`. '
        'After the jobs finish use `bash sync.sh` from this directory locally and run `python3 report.py`, '
        '`python3 class_count_mix/summarize.py` and `python3 write_results.py` in that order. '
        'The prediction bundles remain on Phoenix and in the local ignored bank directories. Their digests are in [files.csv](files.csv).', '',
    ]
    save(ROOT/'RESULTS.md', '\n'.join(docs))
    docs = [
        '# Do class counts improve the final test prediction?', '',
        'The adaptive weight adds little over the direct supervised prototype on clean data. '
        'A fixed equal average is competitive or better. The proposed count rule fails its clean advancement criterion.', '',
        '[Design and formula](PROTOCOL.md) · [Parent experiment](../RESULTS.md)', '',
        '## Same supervised local classifier', '',
        '| Feature bank | Labels | vs direct | vs C&S | vs equal average | vs stronger endpoint per cell | vs best of eight native |',
        '|---|---|---:|---:|---:|---:|---:|',
        *rows(second, ['within_local_direct','within_local_graph','within_local_half','best_endpoint','best_native']), '',
        'The primary score is (1−k/B)p + (k/B)q, where p is the direct prototype softmax, q the C&S extension and k the number of observed classes among B labels. '
        'All four readouts reuse the exact same p and q for every query.', '', common, '',
        '## Same adaptive rule with different covariance', '',
        '| Feature bank | Labels | vs local | vs global | vs earlier panel | vs all measured controls |',
        '|---|---|---:|---:|---:|---:|',
        *rows(second, ['local_adaptive','global_adaptive','earlier_combined','all_controls']), '',
        'The earlier panel is the one used in the [standalone covariance study](../../within_scatter_prototypes_20261212/RESULTS.md). '
        'It includes the older C&S and prototype blends only at the four original screen budgets. '
        'The last column adds the complete standalone, parent graph and current control panels at every budget.', '',
        '## Equal average as a sensitivity check', '',
        'This was the fixed control. Its comparisons below are descriptive follow-up analyses.', '',
        '| Feature bank | Labels | vs direct | vs local 50/50 | vs global 50/50 | vs earlier panel with expanded C&S |',
        '|---|---|---:|---:|---:|---:|',
        *rows(sensitive[sensitive.candidate.eq('within_local_half')], ['within_local_direct','local_half','global_half','earlier_plus_expanded_cs']), '',
        f'The full-budget advancement rule passes in {mix_count} '
        'bank and condition combinations, counting individual rates and pooled families separately. '
        f'Recounted {b["raw_recounts"]:,} prediction vectors from {b["cells"]} cells. '
        f'The {b["endpoint_replays"]:,} replays differed by at most {b["max_endpoint_image_error"]} test image. '
        + (f'Cross-job differences occurred for {drift}. All endpoint comparisons in the table use freshly computed scores from the same job.' if drift else ''), '',
        common_check, '', detail, '', links, '',
        '[Control sensitivity differences](sensitivity.csv) · [Reproduction steps](../RESULTS.md#reproduction)', '',
    ]
    save(MIX/'RESULTS.md','\n'.join(docs))


if __name__ == '__main__':
    write()
