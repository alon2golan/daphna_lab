"""Recompute the Random panel from the pinned feature cache and archived label vectors."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from core import frozen, membership

A=HERE.parent/'ablations'
APP=HERE.parents[3]/'vast_herding_dashboard_20261120'
CACHE=Path('/private/tmp/selection-pilot-20261212')
CHECKS=Path('/private/tmp/rand-panel-20261218')
BUDGETS=list(range(100,2001,100))+list(range(2500,10001,500))


def cache(path, pin=None):
    rel=Path(path).relative_to('/cs/labs/daphna')
    f=(CHECKS/rel if (CHECKS/rel).exists() else CACHE/rel)
    if pin:
        with f.open('rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==pin
    return np.load(f,allow_pickle=False,mmap_mode='r')


def calculate(b):
    ops=frozen()
    m=json.loads((A/(b+'.json')).read_text())
    ann={k:cache(*v) for k,v in m['annotations'].items()}
    clean=cache(Path(m['train']).with_name('train_targets.npy'))
    np.testing.assert_array_equal(clean,ann['clean'])
    if b!='imagenet50':
        np.testing.assert_array_equal(clean,cache(m['human_clean']))
        assert m['annotations']['cifar100n'][1]==m['human_hash']=='fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319'
    el=cache(Path(m['source'])/'inputs/eligible.npy',m['eligible_sha256'])
    x=ops['unit'](cache(m['train'],m['raw_hash'])[el])
    q=ops['unit'](cache(Path(m['view'])/'test_features.npy',m['test_features_sha256']))
    truth=cache(Path(m['view'])/'test_targets.npy',m['test_targets_sha256'])
    order=np.random.default_rng(0).permutation(len(el))[:10000]
    archived=np.load(A/(b+'.npz'))
    np.testing.assert_array_equal(order[:2000],archived['orders'][0])
    near=archived['near']
    assert hashlib.sha256(near.tobytes()).hexdigest()==m['neighbor_hash']
    mu=x.mean(0,dtype=np.float64)
    maps={}
    for name,peers in [('local',near),('global',None)]:
        u,v=ops['transform'](x,q,peers)
        maps[name]=ops['unit'](u[order]-mu).astype('float32'),ops['unit'](v-mu).astype('float32')
        del u,v
    sims=q@x[order].T
    nearest={n:sims[:,:n].argmax(1) for n in BUDGETS}
    del sims
    rows=[]
    for case,y in ann.items():
        labels=y[el[order]]
        if b=='byol' and case in ('clean','cifar100n'):continue
        for n in BUDGETS:
            meta=dict(bank=b,method='random',condition=case,budget=n,draw=0,seed=0,fitted_count=n,
                      membership_key=membership(el[order[:n]],labels[:n]),annotation_sha256=m['annotations'][case][1],
                      classes_seen=len(np.unique(labels[:n])),test_count=len(truth))
            preds={k:ops['predict'](u,v,np.arange(n),labels[:n]) for k,(u,v) in maps.items()}
            preds['one_nn']=labels[nearest[n]]
            rows.append(dict(**meta,**{k:100*float((v==truth).mean()) for k,v in preds.items()}))
        print(b,case,len(rows),flush=True)
    return pd.DataFrame(rows)


if __name__=='__main__':
    frame=pd.concat([calculate(b) for b in ('imagenet50','simclr','byol')],ignore_index=True)
    assert len(frame)==972
    frame.to_csv(APP/'random_panel.csv',index=False,float_format='%.6f')
