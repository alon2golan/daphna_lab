"""Random CIFAR-100 BYOL. Reuse verified legacy VAST results through 10k."""
from pathlib import Path
import json
import os
import subprocess
import numpy as np
import pandas as pd
from vast_herding_dashboard_20261120 import classifier_sync as sync
from vast_herding_dashboard_20261120.budget_bands import BUDGETS

GRID = BUDGETS + list(range(11000, 25001, 1000))
PANEL = Path(__file__).with_name('classifier_random25.csv')
SCORES = PANEL.with_name('classifier_random25_fits.csv')
SOURCE = '/cs/labs/daphna/tomn/projects/random_byol_25000_20261218/export25.py'
EPOCHS = {'mlp': 300, 'supervised': 200, 'itai': 300}


def panel():
    df = pd.read_csv(PANEL)
    assert set(df.condition) == {'clean', 'cifar100n'}
    assert all(g.budget.tolist() == GRID for _, g in df.groupby('condition'))
    assert df.bank.eq('byol').all() and df.method.eq('random').all()
    assert df.seed.eq(0).all() and df.draw.eq(0).all()
    assert df.fitted_count.eq(df.budget).all() and df.test_count.eq(10000).all()
    assert df.groupby('condition').annotation_sha256.nunique().eq(1).all()
    frame = sync.add_itai(df)
    assert frame.itai.notna().equals(frame.budget.le(10000))
    return frame


def combine(records):
    frame = panel()
    for name, epochs in EPOCHS.items():
        if name != 'itai':
            frame[name] = np.nan
        completed = set()
        for row in records[name]:
            mask = frame.budget.eq(row['budget']) & frame.condition.eq(row['condition'])
            if mask.sum() != 1 or any(frame.loc[mask, k].iat[0] != row[k] for k in sync.PAIRS):
                raise ValueError('Mismatched random prefix or annotation vector')
            i = frame.index[mask][0]
            if i in completed or pd.notna(frame.at[i, name]):
                raise ValueError('Duplicate fit')
            completed.add(i)
            assert row['epochs'] == epochs and 1 <= row['epoch'] <= epochs
            assert 0 <= row['correct'] <= 10000 and abs(row[name]-row['correct']/100) < 1e-7
            if name == 'itai':
                assert row['graph_sha256'] == '0d00e08aca15ec2da37c9b99441477c4d0ebea7a0477b37751d8833d2dc4ce69'
                assert 1 <= row['rounds'] <= 50 and row['train_count'] == row['budget'] + row['admitted']
                assert row['steps'] == epochs * ((row['train_count']+99)//100)
                for k in ['rounds', 'admitted']:
                    frame.at[i, 'itai_'+k] = row[k]
            frame.at[i, name] = row[name]
            frame.at[i, name+'_epoch'] = row['epoch']
    return frame


def pull():
    sock = Path(f'/tmp/daphna-lab-ssh-{os.getuid()}/gateway.sock')
    if not sock.is_socket():
        raise OSError('Phoenix offline')
    response = subprocess.run(['ssh', '-S', str(sock), '-o', 'BatchMode=yes', '-o', 'ProxyCommand=false',
                               'tomn@phoenix-gw.cs.huji.ac.il', 'python3', SOURCE],
                              timeout=90, capture_output=True, check=True)
    frame = combine(json.loads(response.stdout))
    sync.update_file(SCORES, frame, list(EPOCHS))
    return frame.groupby('condition')[list(EPOCHS)].count()


def scores(condition):
    frame = pd.read_csv(SCORES) if SCORES.exists() else combine({k: [] for k in EPOCHS})
    result = frame[frame.condition.eq(condition)].sort_values('budget')
    assert result.budget.tolist() == GRID
    return result
