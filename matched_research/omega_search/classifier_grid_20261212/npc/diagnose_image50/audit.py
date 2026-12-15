"""Change only the final mask on the identical saved ImageNet50 acquisition histories."""
import contextlib
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
CACHE = HERE/'cache'
AB = HERE.parents[1]/'ablations'
sys.path.insert(0,str(AB/'long_grid'))
from verify_input import validated, membership
from common import digest

PIN = '3ab1f0aa32d8dacf3dc0d9d841e97ad929645811a2f09f9355295706f9be8122'


def unit(z):
    return z/np.maximum(np.linalg.norm(z,axis=-1,keepdims=True),1e-20)


def cross_validation(x,y):
    # Use the released detector, including its own KFold ordering. It accepts
    # targets for debug only. Pass observed labels in both fields to avoid leakage.
    from CrossValidation import CrossValidation
    train = SimpleNamespace(features=x,noisy_labels=y,targets=y)
    with contextlib.redirect_stdout(io.StringIO()):
        cv=CrossValidation(train,np.arange(len(x)),None,SimpleNamespace(RNG_SEED=0))
    return cv.l_set_is_clean


def predict(a,b,y):
    classes,inv = np.unique(y,return_inverse=True)
    sums = np.zeros((len(classes),a.shape[1]),np.float32)
    np.add.at(sums,inv,a)
    return classes[(b@unit(sums).T).argmax(1)]


def run():
    assert digest(CACHE/'CrossValidation.py')==PIN
    sys.path.insert(0,str(CACHE))
    x,_,_,el,labels,query,truth=validated('imagenet50')
    meta = json.loads((HERE.parent/'imagenet50/manifest.json').read_text())
    saved = pd.read_csv(HERE.parent/'accuracy.csv').query('bank=="imagenet50"').set_index(['condition','budget'])
    mapped = {}
    for head,kind in [('L','local'),('G','global')]:
        root=AB/'class_metric/cache/imagenet50'
        np.testing.assert_array_equal(np.load(root/'common.npz')['target'][-len(truth):],truth)
        mapped[kind]=(np.load(root/f'{head}_unit_x.npy',mmap_mode='r'),
                      unit(np.load(root/f'{head}_unit_q.npy',mmap_mode='r')[-len(truth):]))
    print('scikit-learn',sklearn.__version__,x.shape,'norm',np.linalg.norm(x[:3],axis=-1),flush=True)
    raw_query=unit(query)
    rows=[]
    for case in ('sym50','sym40','sym30','sym20','clean'):
        old = np.empty(0,dtype=int)
        for n in (1000,500,2000,*[k for k in range(100,2001,100) if k not in (1000,500,2000)]):
            src=CACHE/case/'npc'
            cfg=json.loads((src/'config_record.json').read_text())
            assert cfg['annotation_sha256'][case]==meta['annotation_sha256'][case]
            assert cfg['inputs_sha256']['train_features.npy']==meta['features']
            path=src/'fits'/f'{n:05d}'/'fit_inputs.npz'
            row=saved.loc[(case,n)]
            assert digest(path)==row.source_fit_sha256
            d=dict(np.load(path,allow_pickle=False))
            ids,y,aum,mask=[d[k] for k in ('acquired_indices','observed_labels','aum_scores','base_keep')]
            assert len(np.unique(ids))==n and len(ids)==n and mask.sum()==row.fitted_count
            assert membership(el[ids][mask],y[mask])==row.membership_key
            assert aum[mask].min()>aum[~mask].max(initial=-np.inf)
            np.testing.assert_array_equal(y,labels[case][ids])
            if n==2000:
                old=ids
            if len(old):
                np.testing.assert_array_equal(old[:n],ids)
            features=x[ids]
            sims=raw_query@unit(features).T
            masks={'aum':mask,'all':np.ones(n,bool),'cv':cross_validation(features,y)}
            # True training labels are only used *after* all masks are fixed.
            clean=y==labels['clean'][ids]
            for name,keep in masks.items():
                assert keep.any()
                record=dict(condition=case,budget=n,filter=name,labeled_classes=len(np.unique(y)),
                         initially_correct=int(clean.sum()),kept=int(keep.sum()),classes=len(np.unique(y[keep])),
                         kept_correct=int(clean[keep].sum()),dropped_correct=int(clean[~keep].sum()),
                         correct_recall=100*clean[keep].sum()/clean.sum(),purity=100*clean[keep].mean(),
                         min_kept_aum=float(aum[mask].min()),clean_median=float(np.median(aum[clean])),
                         accepted_sha256=membership(el[ids][keep],y[keep]),source_sha256=row.source_fit_sha256)
                preds={'one_nn':y[keep][sims[:,keep].argmax(1)]}
                for key,(a,b) in mapped.items():
                    preds[key]=predict(unit(a[ids[keep]]),b,y[keep])
                for key,pred in preds.items():
                    record[key]=100*(pred==truth).mean()
                    if name=='aum':
                        assert abs(record[key]-row[key])<=.04001,(case,n,key,record[key],row[key])
                rows.append(record)
            print(case,n,[(r['filter'],r['kept'],round(r['global'],2)) for r in rows[-3:]],flush=True)
            pd.DataFrame(rows).sort_values(['condition','budget','filter']).to_csv(CACHE/'preview.csv',index=False)
    df=pd.DataFrame(rows).sort_values(['condition','budget','filter'])
    assert len(df)==300
    df.to_csv(HERE/'paired.csv',index=False,float_format='%.8f')


if __name__=='__main__':
    with threadpool_limits(limits=2):
        run()
