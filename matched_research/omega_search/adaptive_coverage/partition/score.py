"""Verify the exact pairing and summarize native head and 1NN comparisons."""
import argparse
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REFERENCES = ('maxherding', 'uherding', 'bootstrap', 'js')
CONDITIONS = ('clean', 'cifar100n', 'sym20', 'sym30', 'sym40', 'sym50', 'asym20', 'asym30', 'asym40', 'asym50')
ARM_FILES = {
    'partition': ('accuracy.csv', ('partition_population', 'partition_uniform')),
    'static': ('static_accuracy.csv', ('partition_static',)),
    'posterior': ('posterior/native_accuracy.csv', ('posterior_variance', 'count_variance')),
}


def compare(candidate, references, methods):
    data = pd.concat([candidate, references[references.method.isin(REFERENCES)]], ignore_index=True)
    key = ['method', 'condition', 'budget']
    expected = pd.MultiIndex.from_product([[*methods, *REFERENCES], CONDITIONS, range(100, 2001, 100)], names=key)
    if (not data.set_index(key).index.sort_values().equals(expected.sort_values())
            or not data.seed.eq(0).all() or data.groupby('condition').annotation_sha256.nunique().ne(1).any()
            or data.query('budget == 100').groupby('condition').membership_key.nunique().ne(1).any()
            or data[['mlp', 'one_nn', 'membership_key', 'annotation_sha256']].isna().any().any()):
        raise ValueError('Incomplete or unmatched reference/candidate grid')
    output = []
    for metric in ('mlp', 'one_nn'):
        all_rows = data.query('budget >= 400').pivot(index=['condition', 'budget'], columns='method', values=metric)
        name = all_rows.index.get_level_values('condition')
        domains = {c: all_rows[name == c] for c in CONDITIONS}
        domains.update(overall=all_rows, all_symmetric=all_rows[name.str.startswith('sym')],
                       all_asymmetric=all_rows[name.str.startswith('asym')])
        for domain, part in domains.items():
            for method in methods:
                refs = list(REFERENCES)
                if method == 'posterior_variance':
                    refs.append('count_variance')
                delta = part[refs].rsub(part[method], axis=0).round(5)
                simultaneous = int(delta[list(REFERENCES[:3])].gt(0).all(axis=1).sum())
                passed = simultaneous >= 14 and delta[list(REFERENCES[:3])].mean().min() >= 0.5
                for ref in refs:
                    d = delta[ref]
                    output.append(dict(method=method, metric=metric, domain=domain, reference=ref, n=len(d),
                                       mean_pp=d.mean(), wins=int(d.gt(0).sum()), ties=int(d.eq(0).sum()),
                                       simultaneous_wins=simultaneous, condition_gate=bool(passed) if domain in CONDITIONS else None))
    return pd.DataFrame(output)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('study', choices=ARM_FILES, default='partition', nargs='?')
    study = p.parse_args().study
    path, methods = ARM_FILES[study]
    result = compare(pd.read_csv(HERE/path), pd.read_csv(HERE.parents[1]/'results/accuracy.csv'), methods)
    target = (HERE/path).with_name('summary.csv' if study == 'partition' else f'{study}_native_summary.csv')
    result.to_csv(target, index=False, float_format='%.5f')
