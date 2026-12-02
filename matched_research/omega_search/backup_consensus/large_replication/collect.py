"""Join newly exported consensus measurements against the archived paired controls."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
KEY = ['seed', 'condition', 'budget', 'annotation_sha256', 'eligible_training_rows_sha256']
REFERENCES = ['maxherding', 'bootstrap', 'risk_only']


def collect(export):
    scores = pd.concat([pd.read_csv(export / f'paired_{i}.csv') for i in range(4)], ignore_index=True)
    expected = pd.MultiIndex.from_product([(20261207, 20261208), ('cifar100n','clean'), range(100,2001,100)],
                                          names=['seed','condition','budget'])
    actual = scores.set_index(expected.names).index
    if not actual.is_unique or not actual.sort_values().equals(expected.sort_values()):
        raise ValueError('Incomplete large-pool experiment')
    if scores.membership_key.isna().any() or not scores.backup_consensus.between(0,100).all():
        raise ValueError('Unverified consensus observations')
    archive = pd.read_csv(HERE.parents[1] / 'sparse/all_40k_paired.csv')
    archive = archive[archive.condition.isin(['clean','cifar100n'])]
    paired = scores.merge(archive[KEY + REFERENCES], on=KEY, suffixes=('', '_original'), validate='one_to_one')
    if len(paired) != 80:
        raise ValueError('Reference or pool digest mismatch')
    for arm in REFERENCES:
        np.testing.assert_allclose(paired[arm], paired[arm+'_original'], rtol=0, atol=1e-12)
        np.testing.assert_allclose(paired['vs_'+arm+'_pp'], paired.backup_consensus-paired[arm], atol=1e-8)
    scores.sort_values(expected.names).to_csv(HERE/'paired.csv', index=False, float_format='%.2f')


if __name__ == '__main__':
    collect(Path(sys.argv[1]))
