"""Stage only verified row indices, order digests and paths. Features stay in the lab."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from hashlib import sha256

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from core import validated, metadata, labeled, membership, local, LIB, CACHE, digest
from fetch import CASE, P
from bank import HUMAN_SHA, SHARED

def stage(bank):
    meta=metadata(bank)
    _,_,_,eligible,obs,_,truth=validated(bank)
    view,feat,_=CASE[bank]
    meta.update(train=str(feat),view=str(view),
                raw_hash=json.loads((SHARED/bank/'order_audit.json').read_text())['feature_sha256'],
                human_clean=str(P/'cifar100n_expansion_20261129/inputs/clean.npy'),human_hash=HUMAN_SHA)
    near=np.load(CACHE/f'{bank}_exact13.npy').astype(np.int32)
    meta['neighbor_hash']=json.loads((LIB/'prototype_maxherding_20261211'/bank/'audit.json').read_text())['neighbor_hash']
    assert sha256(near.tobytes()).hexdigest()==meta['neighbor_hash']
    orders=[np.random.default_rng(i).permutation(len(eligible))[:2000] for i in range(10)]
    orders.append(labeled(bank,'maxherding','clean',eligible,obs['clean']))
    if bank=='imagenet50':
        with np.load(local(P/'cov085_20261215/orders/clean/probcover.npz')) as h:
            ids=h['local']
            np.testing.assert_array_equal(eligible[ids],h['rows'])
    else:
        ids=labeled(bank,'probcover','clean',eligible,obs['clean'])
    orders.append(ids)
    assert all(len(np.unique(o))==len(o)==2000 and o.min()>=0 and o.max()<len(eligible) for o in orders)
    meta['cases']=['clean','sym20','sym30','sym40','sym50']+([] if bank=='imagenet50' else ['cifar100n'])
    meta['radius']=.85 if bank=='imagenet50' else .65
    archive=pd.read_csv(LIB.parents[1]/'vast_herding_dashboard_20261120/paper_classifiers.csv')
    existing=archive[archive.bank.eq(bank)].set_index(['method','condition','budget'])
    rows=[]
    for a,seq in enumerate(orders):
        for c in meta['cases']:
            for b in range(100,2001,100):
                ix=seq[:b]
                key=membership(eligible[ix],obs[c][ix])
                method='random' if a<10 else ['maxherding','probcover'][a-10]
                if a>=10:
                    row=existing.loc[method,c,b]
                    assert key==row.membership_key and row.annotation_sha256==meta['annotations'][c][1]
                rows.append(dict(bank=bank,selection=a,method=method,seed=a if a<10 else 0,condition=c,budget=b,
                                 membership_key=key,annotation_sha256=meta['annotations'][c][1],classes=len(np.unique(obs[c][ix]))))
    pd.DataFrame(rows).to_csv(HERE/f'{bank}_pairs.csv',index=False)
    np.savez(HERE/f'{bank}.npz',orders=np.array(orders),near=near)
    meta['input_hash']=digest(HERE/f'{bank}.npz')
    (HERE/f'{bank}.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(bank,len(rows),flush=True)

if __name__=='__main__':
    for b in ['byol','simclr','imagenet50']:stage(b)
