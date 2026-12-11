"""Append verified original-draw control cells to the previously recovered paper archive."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FRESH = {"asym20", "asym30", "asym40", "asym50"}
BANKS = {"simclr", "imagenet50"}
BUDGETS = set(range(100,1401,100))
HEAD = {100,400,800,1400}


def collect(complete):
    archive = pd.read_csv(HERE / 'accuracy.csv')
    archive = archive[~archive.condition.isin(FRESH)]
    assert len(archive) == 154 and archive.one_nn.notna().all() and archive.mlp.notna().all()
    table = pd.read_csv(HERE.parent/'archive_native.csv')
    hashes = table.groupby(['bank','condition']).annotation_sha256.agg('unique')
    pieces=[archive]; seen=set()
    for path in sorted((HERE/'exports').glob('*/*.csv')):
        bank,case=path.parent.name,path.stem
        if case not in FRESH: continue
        assert bank in BANKS
        audit=json.loads(path.with_suffix('.json').read_text())
        data=pd.read_csv(path)
        assert len(data)==14 and set(data.budget)==BUDGETS
        assert len(audit['history_sha256'])==14 and audit['first100_equals_released_clean']
        assert data.bank.eq(bank).all() and data.condition.eq(case).all() and data.seed.eq(0).all()
        assert data.order_sha256.eq(audit['order_sha256']).all()
        assert data.annotation_sha256.eq(audit['annotation_sha256']).all()
        assert list(hashes.loc[bank,case])==[audit['annotation_sha256']]
        assert data.membership_key.str.fullmatch('[a-f0-9]{64}').all()
        assert data.one_nn.between(0,100).all() and data.mlp.dropna().between(0,100).all()
        assert set(data.loc[data.mlp.notna(),'budget'])==HEAD
        np.testing.assert_allclose(100*data.one_nn_correct/data.test_count,data.one_nn,atol=1e-6)
        seen.add((bank,case));pieces.append(data)
    if complete:
        assert seen=={(b,c) for b in BANKS for c in FRESH}, f'Incomplete original asymmetric trajectories: {seen}'
    result=pd.concat(pieces,ignore_index=True).sort_values(['bank','condition','budget'])
    assert not result.duplicated(['bank','condition','budget']).any()
    result.to_csv(HERE/'accuracy.pending',index=False,float_format='%.6f')
    (HERE/'accuracy.pending').replace(HERE/'accuracy.csv')
    summary=(result.groupby(['bank','condition']).agg(budgets=('budget','size'),mlp_budgets=('mlp','count'),
        mean_mlp=('mlp','mean'),mean_one_nn=('one_nn','mean')).reset_index())
    summary.to_csv(HERE/'available_summary.csv',index=False,float_format='%.6f')
    print(f'{len(result)} 1NN, {result.mlp.notna().sum()} native MLP, {len(seen)}/8 additional released trajectories')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--complete',action='store_true')
    collect(p.parse_args().complete)
