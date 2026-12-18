"""Match new Random fits to the frozen panel. Never fill a missing accuracy by interpolation."""
import gzip
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

from vast_herding_dashboard_20261120 import classifier_sync as sync, random25
from vast_herding_dashboard_20261120.budget_bands import BUDGETS

PANEL=Path(__file__).with_name('random_panel.csv')
FITS=PANEL.with_name('random_panel_fits.csv')
REMOTE='/cs/labs/daphna/tomn/projects/random_panel_20261218/export_random.py'
SPECIAL={('byol','clean'),('byol','cifar100n')}
METRICS=['local','global','one_nn']
TRAINED=['mlp','itai','supervised']


def panel():
    df=pd.read_csv(PANEL)
    assert not df.duplicated(sync.IDENTITY).any() and len(df)==972
    assert df.seed.eq(0).all() and df.draw.eq(0).all() and df.method.eq('random').all()
    assert df.fitted_count.eq(df.budget).all() and df[METRICS].notna().all().all()
    assert df.test_count.eq(np.where(df.bank.eq('imagenet50'),2500,10000)).all()
    assert all(g.budget.tolist()==BUDGETS for _,g in df.groupby(['bank','condition']))
    anchors=pd.read_csv(sync.ITAI)[['bank','condition','annotation_sha256']].drop_duplicates()
    assert len(df.merge(anchors,validate='m:1'))==len(df)
    assert set(zip(df.bank,df.condition))==set(zip(anchors.bank,anchors.condition))-SPECIAL
    return df


def combine(data):
    base=panel()
    graphs=pd.read_csv(sync.ITAI).groupby('bank').graph_sha256.unique()
    df=base.set_index(sync.IDENTITY).sort_index()
    for name in TRAINED:
        df[name]=np.nan
        df[name+'_epoch']=np.nan
        for r in data[name]:
            index=tuple(r[k] for k in sync.IDENTITY)
            if index not in df.index or pd.notna(df.at[index,name]):
                raise ValueError('Duplicate or unexpected random fit')
            if any(df.at[index,k]!=r[k] for k in sync.PAIRS if k not in sync.IDENTITY):
                raise ValueError('Mismatched random label set')
            assert 0<=r['correct']<=r['test_count']
            assert abs(100*r['correct']/r['test_count']-r[name])<1e-7
            epochs=90 if name=='supervised' and r['bank']=='imagenet50' else random25.EPOCHS[name]
            assert 1<=r['epoch']<=r['epochs']==epochs
            if name=='itai':
                assert list(graphs[r['bank']])==[r['graph_sha256']]
                assert 1<=r['rounds']<=50 and r['train_count']==r['fitted_count']+r['admitted']
                assert r['steps']==300*((r['train_count']+99)//100)
                for k in ['rounds','admitted']:df.at[index,'itai_'+k]=r[k]
            df.at[index,name]=r[name]
            df.at[index,name+'_epoch']=r['epoch']
    return df.reset_index()


def pull():
    sock=Path(f'/tmp/daphna-lab-ssh-{os.getuid()}/gateway.sock')
    if not sock.is_socket():
        raise OSError('Phoenix offline')
    reply=subprocess.run(['ssh','-S',str(sock),'-o','BatchMode=yes','-o','ProxyCommand=false',
                          'tomn@phoenix-gw.cs.huji.ac.il','python3',REMOTE],
                         capture_output=True,timeout=150,check=True)
    df=combine(json.loads(gzip.decompress(reply.stdout)))
    sync.update_file(FITS,df,TRAINED)
    return df.groupby('bank')[TRAINED].count()


def scores(bank,case):
    if (bank,case) in SPECIAL:
        return random25.scores(case)
    df=pd.read_csv(FITS) if FITS.exists() else combine(dict.fromkeys(TRAINED,[]))
    result=df[df.bank.eq(bank)&df.condition.eq(case)].sort_values('budget').copy()
    assert result.budget.tolist()==BUDGETS
    if bank=='simclr':
        # Raw images, split, labels and order are identical across CIFAR feature banks.
        src=(random25.scores(case) if ('byol',case) in SPECIAL else
             df[df.bank.eq('byol')&df.condition.eq(case)])
        keys=[k for k in sync.PAIRS if k!='bank']
        take=['supervised','supervised_epoch']
        result=result.drop(columns=take).merge(src[keys+take],on=keys,validate='1:1')
        if len(result)!=len(BUDGETS):
            raise ValueError('Raw-image control has different labeled examples')
    return result
