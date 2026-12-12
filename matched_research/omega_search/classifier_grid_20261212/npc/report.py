"""Recount predictions and verify membership against the pinned local benchmark cache."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from npc_data import ROOT, P, GRAPH, PROTO, HUMAN, BANKS, cases, budgets, cells, read, sha, save
sys.path.insert(0,str(P/'selection_pilot_20261212'))
from bank import checked, local, metadata, CASE, P as PHOENIX

KEY=['bank','method','condition','budget','seed','membership_key','annotation_sha256','fitted_count']
METRICS=['local','global','one_nn','mlp','five_nn','npc_linear']


def inputs(b, meta):
    alias=b if b in CASE else 'byol'
    anchor=metadata(alias)
    view,train,_=CASE[alias]
    assert meta['eligible']==anchor['eligible_sha256']
    assert meta['targets']==anchor['test_targets_sha256']
    assert meta['annotation_sha256']=={k:h for k,(_,h) in anchor['annotations'].items()}
    observed={c:checked(local(f),h) for c,(f,h) in anchor['annotations'].items()}
    clean=np.load(local(train.with_name('train_targets.npy')),allow_pickle=False)
    np.testing.assert_array_equal(clean,observed['clean'])
    if b!='imagenet50':
        assert clean.shape==observed['cifar100n'].shape==(50000,)
        np.testing.assert_array_equal(clean,np.load(local(PHOENIX/'cifar100n_expansion_20261129/inputs/clean.npy')))
        assert meta['annotation_sha256']['cifar100n']==HUMAN
    eligible=checked(local(Path(anchor['source'])/'inputs/eligible.npy'),meta['eligible'])
    truth=checked(local(view/'test_targets.npy'),meta['targets'])
    return eligible,observed,truth


def prior(b,d):
    if b not in CASE:
        return {}
    key=['bank','condition','budget','seed','annotation_sha256']
    summary={}
    for name,file in [('prototypes',PROTO/b/'accuracy.csv'),('asymmetric',PROTO/b/'asymmetric_readout.csv'),
                      ('original',GRAPH/b/'npc_native.csv')]:
        other=pd.read_csv(file)
        if name=='original':
            other=other.loc[other.method.eq('npc_original')]
        match=d.merge(other,on=key,suffixes=('','_previous'),validate='one_to_one')
        assert len(match)==len(other)
        assert match.source_fit_sha256.eq(match['source_fit_inputs_sha256' if name=='prototypes' else 'fit_sha256']).all()
        if name=='asymmetric':
            assert match.membership_key.eq(match.retained_key).all()
        if name=='prototypes':
            assert match.fitted_count.eq(match.kept).all()
        fields={'npc_linear':'npc_original'}
        if name=='prototypes':
            fields.update(one_nn='one_nn_kept',local='local_previous',**{'global':'global_previous'})
        if name=='asymmetric':
            fields.update(local='local_previous')
        if name=='original':
            fields=dict(npc_linear='mlp_previous',one_nn='one_nn_previous')
        diff={col:float((match[col]-match[ref]).abs().max()) for col,ref in fields.items()}
        for col,val in diff.items():
            assert val < (1e-6 if col=='npc_linear' else 100/float(match.test_count.iloc[0])+1e-7), (b,name,col,val)
        summary[name]=dict(n=len(match),max_absolute_difference_pp=diff)
    return summary


def verify(b):
    folder=ROOT/b
    meta=read(folder/'manifest.json')
    eligible,observed,truth=inputs(b,meta)
    d=pd.read_csv(folder/'readouts.csv')
    hist=pd.read_csv(folder/'histories.csv')
    assert d[hist.columns].equals(hist)
    assert len(d)==sum(len(budgets(b,c)) for c in cases(b))
    assert d.bank.eq(b).all() and d.method.eq('npc').all() and d.seed.eq(0).all()
    assert d.test_count.eq(len(truth)).all()
    if 'k_available' not in d:
        assert d.fitted_count.min()>=5
        d['k_available']=5
        d['available_nn']=d.five_nn
    assert d.k_available.eq(d.fitted_count.clip(upper=5)).all()
    assert d.five_nn.isna().eq(d.fitted_count.lt(5)).all()
    files=sorted((folder/'native').glob('*.csv'))
    if files:
        native=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
        assert native.epochs.eq(300).all() and native.best_epoch.between(1,300).all()
        assert native.optimizer_steps.ge(300).all() and native.model_sha.str.len().eq(64).all()
        d=d.merge(native,on=list(hist.columns),how='left',validate='one_to_one')
        assert d.mlp.count()==len(native)
    else:
        d['mlp']=np.nan
    lookup=d.set_index(['condition','budget'])
    assert lookup.index.is_unique
    for c in cases(b):
        assert sha(folder/'retained'/f'{c}.npz')==meta['retained_sha256'][c]
        f=folder/'mlp_predictions'/f'{c}.npz'
        preds={}
        if f.is_file():
            with np.load(f) as z:
                preds.update({key:z[key] for key in z.files})
        with np.load(folder/'predictions'/f'{c}.npz') as z:
            preds.update({key:z[key] for key in z.files})
        for rec,ids,raw,y in cells(b,c):
            n=int(rec['budget'])
            r=lookup.loc[(c,n)]
            assert r['annotation_sha256']==meta['annotation_sha256'][c]
            np.testing.assert_array_equal(eligible[ids],raw)
            np.testing.assert_array_equal(observed[c][raw],y)
            for col in ('local','global','one_nn','five_nn','mlp'):
                if col=='mlp' and pd.isna(r[col]):
                    continue
                pred=preds[f'{col}_{n}']
                assert pred.shape==truth.shape
                if col!='mlp':
                    assert np.isin(pred,y).all()
                target=r['available_nn'] if col=='five_nn' else r[col]
                assert abs(100*np.mean(pred==truth)-target)<1e-7
                if col=='five_nn' and len(y)>=5:
                    assert target==r[col]
    audit=dict(total=len(d),mlp=int(d.mlp.count()),strict_five_nn=int(d.five_nn.count()),
               minimum_retained=int(d.fitted_count.min()),prior_matches=prior(b,d))
    return d,audit


def main():
    all_rows=[]
    audit={}
    for b in BANKS:
        if not (ROOT/b/'readouts.csv').exists():
            continue
        d,report=verify(b)
        audit[b]=report
        print(b,len(d),'MLP',report['mlp'],'strict 5NN',report['strict_five_nn'],flush=True)
        all_rows.append(d)
    data=pd.concat(all_rows,ignore_index=True)
    assert not data.duplicated(KEY[:5]).any()
    display=KEY+METRICS
    data=data[display+[k for k in data if k not in display]]
    coverage=data.groupby(['bank','condition'],sort=False).agg(cells=('budget','size'),min_budget=('budget','min'),
        max_budget=('budget','max'),minimum_retained=('fitted_count','min'),**{name:(name,'count') for name in METRICS}).reset_index()
    gaps=data.loc[data.five_nn.isna(),KEY+['k_available']]
    for name,frame in [('coverage',coverage),('strict_5nn_exclusions',gaps),('accuracy',data)]:
        tmp=ROOT/(name+'.pending')
        frame.to_csv(tmp,index=False)
        tmp.replace(ROOT/(name+'.csv'))
    save(ROOT/'verification.json',audit)


if __name__=='__main__':
    main()
