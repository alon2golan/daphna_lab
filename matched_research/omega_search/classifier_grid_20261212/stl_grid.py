"""Frozen STL-10 acquisitions, both annotation draws, original full data MLP."""
from core import ALL, CACHE, HERE, LIB, digest, frozen, gallery, membership, plural
import transfer
import json
import numpy as np
import pandas as pd


def run():
    path=CACHE/'stl10'
    pins=json.loads((LIB/'prototype_stl10_20261211/manifest.json').read_text())['files']
    def load(name):
        f=path/'inputs'/(name+'.npy')
        assert digest(f)==pins[name]
        return np.load(f,allow_pickle=False)
    ops=frozen()
    train,test=load('train_features'),load('test_features')
    truth=load('test_targets')
    assert len(train)==5000 and len(test)==len(truth)==8000
    near=transfer.neighbors(train)
    z=ops['unit'](train)
    x=ops['unit'](test)
    center=z.mean(axis=0,dtype=np.float64)
    maps={m:tuple(ops['unit'](v-center).astype(np.float32) for v in ops['transform'](z,x,g))
          for m,g in [('local',near),('global',None)]}
    clean=load('train_targets')
    radius=json.loads((LIB/'prototype_stl10_20261211/calibration.json').read_text())['radius']
    scores=[]
    for method in ALL:
        src=path/('authors_readouts' if method=='maxherding' else 'readouts')
        frames=[pd.read_csv(p) for stage in ('screen','expand') for p in src.glob(f'{method}_{stage}_*.csv')]
        frames.extend(pd.read_csv(p) for p in (HERE/'supplemental'/src.name).glob(f'{method}_fill_clean.csv'))
        data=pd.concat(frames,ignore_index=True)
        assert data.seed.eq(0).all() and data.test_count.eq(len(truth)).all()
        table=data.pivot(index=['condition','noise_draw','annotation_sha256','membership_key','budget'],
                         columns='method',values='accuracy')
        memo={}
        for case in ('train_targets',*[f'sym{r}_draw{d}' for r in (20,30,40,50) for d in (21,22)]):
            c,draw=('clean',-1) if case=='train_targets' else (case.split('_')[0],int(case[-2:]))
            y=clean if c=='clean' else load(case)
            if method=='maxherding':
                ids=np.load(path/'authors_maxherding.npy')
            else:
                name=method+('_'+('clean' if c=='clean' else case) if method=='uherding' else '')
                with np.load(path/'orders'/(name+'.npz')) as h:
                    ids=h['rows']
                    if method=='uherding':
                        np.testing.assert_array_equal(y[ids],h['known'])
            assert len(set(ids))==len(ids)==1400 and min(ids)>=0 and max(ids)<5000
            h=ids.tobytes()
            if h not in memo:
                memo[h]=gallery(z,x,ids)
            for step,b in enumerate(range(100,1401,100)):
                sel=ids[:b]
                known=y[sel]
                key=membership(sel,known)
                nn=y[memo[h][step]]
                one=100*np.mean(nn[:,0]==truth)
                five=100*np.mean(plural(nn)==truth)
                vals={m:100*np.mean(ops['predict'](*pair,sel,known)==truth) for m,pair in maps.items()}
                index=(c,draw,pins[case],key,b)
                mlp=np.nan
                if index in table.index:
                    ref=table.loc[index]
                    assert abs(one-ref[method+'_one_nn'])<=.01251
                    mlp=ref[method+'_native']
                scores.append(dict(bank='stl10',method=method,condition=c,draw=draw,budget=b,seed=0,
                    membership_key=key,annotation_sha256=pins[case],fitted_count=b,
                    **vals,one_nn=one,mlp=mlp,five_nn=five,test_count=len(test),
                    radius=radius if method=='pc_calibrated' else .65 if method=='probcover' else np.nan))
        count=sum(1 for s in scores if s['method']==method and np.isfinite(s['mlp']))
        print(method,len(table),'matched',count,flush=True)
        assert count==len(table)
    out=HERE/'main/stl10'
    out.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(scores).to_csv(out/'accuracy.csv',index=False,float_format='%.6f')


if __name__=='__main__':
    run()
