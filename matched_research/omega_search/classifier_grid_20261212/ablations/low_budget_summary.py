"""Reproduce the 100–2,000-label comparison against the stronger original in each cell."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
from vast_herding_dashboard_20261120 import neighbour_ablations as a


def summarize():
    bundle = a.bundle_with_metrics()
    regimes = ('clean', 'sym', 'human')
    valid = {c: a.select(bundle, 'all', c, 'all', 0, 0) for c in regimes}
    assert list(a.BUDGETS[:20]) == list(range(100, 2001, 100))
    rows = []
    for case in regimes:
        validation = valid[case]
        assert len(validation) == 509
        val_rank = sorted(validation, key=lambda k: -validation[k][:,:20].mean())
        for draw in (0, 3):
            data = a.select(bundle, 'all', case, 'all', draw, 1)
            ref = np.maximum(data[a.REF], data[a.GLOB])[:,:20]
            for k, test in data.items():
                scores = test[:,:20]
                gap = (scores - ref).round(8)
                banks = gap.reshape(-1, 3, 4 if case == 'sym' else 1, 20).mean(axis=(1, 2, 3))
                rows.append(dict(labels=case, run='repeat mean' if draw else 'original',
                                 variant=k, name=a.label(k), validation_rank=val_rank.index(k)+1,
                                 accuracy=scores.mean(), gain_pp=gap.mean(), wins=(gap>0).sum(),
                                 pairs=gap.size, budgets_won=(gap.mean(0).round(7)>0).sum(),
                                 byol=banks[0], simclr=banks[1],
                                 imagenet50=banks[2] if len(banks)>2 else None))
    return pd.DataFrame(rows).sort_values(['labels','run','validation_rank'])


if __name__ == '__main__':
    report = summarize()
    report.to_csv(HERE/'low_budget_summary.csv', float_format='%.5f', index=False)
    print(report[report.variant.isin(['fusion0.4_b30','fusion0.4_b60'])].to_string(index=False))
