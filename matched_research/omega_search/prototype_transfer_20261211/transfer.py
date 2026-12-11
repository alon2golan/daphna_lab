"""Use frozen local/global prototype code on verified original NPC retained observations."""
import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

P=Path('/cs/labs/daphna/tomn/projects')
ROOT=Path(__file__).resolve().parent
CASES=('clean','sym20','sym30','sym40','sym50','cifar100n')
BUDGETS=range(100,1401,100)
PINS={'score.py':'d8f0a450ff15fc12176f3dad532ccc1590943d51d3d523a64e2f093899a1ac28',
      'geometry.py':'26905f77c39304926147b7af7b256bc720e00be8cb9eed79ce901339973399b0',
      'prototypes.py':'72a17dd7544abbf9f36da3d7d94a6a6b3c269e8be5e151f799b610351d77868a'}
HUMAN_SHA='fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319'


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda:f.read(8<<20),b''):h.update(data)
    return h.hexdigest()


def read(path):return json.loads(path.read_text())


def original(root_ok):
    state={'np':np}
    for name, functions in [('score.py',('unit','classify')),('geometry.py',('local_residuals','transform')),
                            ('prototypes.py',('feature_banks','predict'))]:
        path=ROOT/'frozen'/name
        if sha(path)!=PINS[name]:raise ValueError(f'Changed original source {name}')
        source=path.read_text()
        for node in ast.parse(source).body:
            if isinstance(node,ast.FunctionDef) and node.name in functions:
                fn=ast.get_source_segment(source,node)
                if node.name=='feature_banks' and not root_ok:
                    marker='    # Hellinger map'
                    assert fn.count(marker)==1
                    fn=fn.split(marker)[0]+'    return banks\n'
                exec(compile(fn,str(path),'exec'),state)
    return state


def neighbors(x):
    # Exact raw cosine, using float64 before normalization. Never include a test/validation row.
    z=x.astype(np.float64); z/=np.linalg.norm(z,axis=1,keepdims=True)
    n=len(z); result=np.empty((n,13),np.int32)
    for lo in range(0,n,96):
        similarity=z[lo:lo+96]@z.T
        for i,view in enumerate(similarity,lo):
            view[i]=-np.inf
            cutoff=np.partition(view,n-13)[n-13]
            above=np.flatnonzero(view>cutoff); tied=np.flatnonzero(view==cutoff)[:13-len(above)]
            ids=np.r_[above,tied]; result[i]=ids[np.lexsort((ids,-view[ids]))]
            if i % max(1,n//31)==0:
                np.testing.assert_array_equal(result[i],np.lexsort((np.arange(n),-view))[:13])
    assert np.all(result != np.arange(n)[:,None])
    return result


def archive(bank):
    image=bank=='imagenet50'
    src=P/'imagenet50_covsplit_20261208' if image else P/'cifar100_covsplit_20261208'/bank
    archive=P/'cifar100_published_controls_45k_20261129' if bank=='byol' else src/'npc_reference'
    view=archive/'inputs'
    if image:
        meta=read(view/'manifest.json'); ids=src/'inputs/eligible.npy'; inputs=src/'inputs'; bankdir=inputs/'bank'
        annotation={c:(inputs/f'{c}.npy',meta['annotation_sha256'][c]) for c in CASES[:-1]}
        native_pins={k[:-4]:v for k,v in meta['inputs_sha256'].items()}
        sources={k.removesuffix('.npy'):bankdir/k for k in read(inputs/'bank_hashes.json')}
        source_pins={k.removesuffix('.npy'):v for k,v in read(inputs/'bank_hashes.json').items()}
    else:
        meta=read(view/'inputs.json');ids=view/'global_rows.npy'
        annotation={c:(Path(meta['annotations'][c]['full']),meta['annotations'][c]['full_sha256']) for c in CASES}
        native_pins=meta['bank_sha256']; source_pins=meta['original_sha256']
        info=read(src/'inputs/provenance.json')['files']
        sources={k:Path(info[k.replace('_','.') if 'features' in k else k.split('_')[0]+'.labels'])
                 for k in ['train_features','test_features','train_targets','test_targets']}
        human=P/'cifar100n_expansion_20261129/inputs'
        np.testing.assert_array_equal(np.load(sources['train_targets']),np.load(human/'clean.npy'))
        assert sha(human/'human.npy')==annotation['cifar100n'][1]==HUMAN_SHA
    for k,path in sources.items(): assert sha(path)==source_pins[k]
    assert sha(ids)==meta['eligible_sha256'] and sha(src/'inputs/eligible.npy')==sha(ids)
    eligible=np.load(ids)
    for k in ('train_features','test_features','train_targets','test_targets'):
        path=view/f'{k}.npy'; assert sha(path)==native_pins[k]
        original_bank=np.load(sources[k],mmap_mode='r'); actual=np.load(path,mmap_mode='r')
        if k.startswith('train'):
            for lo in range(0,len(eligible),2048):
                np.testing.assert_array_equal(original_bank[eligible[lo:lo+2048]],actual[lo:lo+2048])
        else:np.testing.assert_array_equal(original_bank,actual)
    assert len(np.unique(eligible))==len(eligible)==(57847 if image else 45000)
    observed={}
    for c,(f,h) in annotation.items():
        assert sha(f)==h
        observed[c]=np.load(f)[eligible]
        if not image:
            assert sha(view/f'{c}.npy')==meta['annotations'][c]['subset_sha256']
            np.testing.assert_array_equal(observed[c],np.load(view/f'{c}.npy'))
    truth=np.load(view/'test_targets.npy');np.testing.assert_array_equal(np.bincount(truth),np.full(50 if image else 100,50 if image else 100))
    return (archive if image else archive/'runs'),src,view,eligible,annotation,observed,truth


def historical(run,src,bank,case,method,eligible,obs,h):
    folder=run/case/method
    image=bank=='imagenet50'
    cli=read(folder/'config_record.json')['cli'] if image else read(folder/'actual_cli.json')
    for flag,expected in [('--al',method),('--lnl','aum'),('--max_epoch','500')]:assert cli[cli.index(flag)+1]==expected
    cells=read(folder/'summary.json'); cells=cells if image else cells['cells']
    summary={r['budget']:r for r in cells}
    before=np.empty(0,int); result={}
    for b in BUDGETS:
        f=folder/'fits'/f'{b:05d}'; key=f/'fit_inputs.npz'; record=read(f/'baseline_result.json')
        assert record==summary[b] and sha(key)==record['fit_inputs_sha256']
        with np.load(key,allow_pickle=False) as data:
            ix,ys,keep=(data[k] for k in ['acquired_indices','observed_labels','base_keep'])
        assert ix.shape==ys.shape==keep.shape==(b,) and len(np.unique(ix))==b and 0<=ix.min()<=ix.max()<len(eligible)
        assert keep.dtype==np.bool_ and int(keep.sum())==record['kept'] and keep.any()
        np.testing.assert_array_equal(ix[:-100],before); before=ix.copy()
        np.testing.assert_array_equal(ys,obs[ix]);nn=None
        if image:
            order=src/'orders'/case/f'{method}.npz'
            if not order.is_file():order=order.with_suffix('.partial.npz')
            with np.load(order) as saved:
                np.testing.assert_array_equal(saved['rows'][:b],eligible[ix]); np.testing.assert_array_equal(saved['known'][:b],ys)
        else:
            other=read(f/'paired_metrics.json'); assert other['annotation_sha256']==h and other['kept']==int(keep.sum()) and other['seed']==0
            assert np.isclose(other['released_linear'],record['accuracy'],rtol=0,atol=1e-7);nn=other['one_nn_kept']
            with np.load(f/'global_history.npz') as saved:
                for k,arr in [('global_rows',eligible[ix]),('observed_labels',ys),('kept',keep)]: np.testing.assert_array_equal(saved[k],arr)
        result[b]=(ix[keep],ys[keep],record,nn)
    return result


def run(bank):
    history,src,view,eligible,annotation,observed,truth=archive(bank)
    x=np.load(view/'train_features.npy',mmap_mode='r');test=np.load(view/'test_features.npy',mmap_mode='r')
    assert np.isfinite(x).all() and np.isfinite(test).all()
    root_ok=bool(np.min(x)>=0 and np.min(test)>=0)
    frozen=original(root_ok); unit=frozen['unit']; train_unit=unit(x);test_unit=unit(test)
    near=neighbors(x)
    print(bank,'audited eligible neighbors',near.shape,'positive feature map allowed',root_ok,flush=True)
    banks=frozen['feature_banks'](x,test,near)
    assert set(banks)==({'simple','plain','local','global','root','root_global','root_local'} if root_ok else {'simple','plain','local','global'})
    dest=ROOT/bank;dest.mkdir(parents=True,exist_ok=True)
    audit=dict(bank=bank,eligible=len(eligible),test=len(truth),features=sha(view/'train_features.npy'),test_features=sha(view/'test_features.npy'),
        test_targets=sha(view/'test_targets.npy'),source_sha256=PINS,train_min=float(np.min(x)),test_min=float(np.min(test)),hellinger_valid=root_ok,
        neighbors=13,raw_neighbor_order_sha256=hashlib.sha256(near.astype('<i4').tobytes()).hexdigest(),balanced_classes=len(np.unique(truth)))
    (dest/'audit.json').write_text(json.dumps(audit,indent=2))
    results=[]
    for c,(_,h) in annotation.items():
        histories={m:historical(history,src,bank,c,m,eligible,observed[c],h) for m in ('npc','weighted_npc')}
        for b in BUDGETS:
            ids,y,record,norm=histories['npc'][b]
            row=dict(bank=bank,condition=c,budget=b,seed=0,annotation_sha256=h,source_fit_inputs_sha256=record['fit_inputs_sha256'],
                test_count=len(truth),kept=len(y),represented_classes=len(np.unique(y)),npc_original=record['accuracy'],
                weighted_npc_original=histories['weighted_npc'][b][2]['accuracy'],weighted_fit_inputs_sha256=histories['weighted_npc'][b][2]['fit_inputs_sha256'])
            pred=frozen['classify'](test_unit,train_unit[ids],y); row['one_nn_kept']=100*np.mean(pred==truth)
            if norm is not None:np.testing.assert_allclose(norm,row['one_nn_kept'],atol=.021,rtol=0)
            for method,(train,heldout) in banks.items():
                pred=frozen['predict'](train,heldout,ids,y,euclidean=method=='simple')
                row[method]=100*np.mean(pred==truth)
                if method in ('local','global','root_local','root_global'):
                    row[method+'_prediction_sha256']=hashlib.sha256(pred.astype('<i8').tobytes()).hexdigest()
            results.append(row)
        with (dest/'accuracy.pending').open('w') as f:
            out=csv.DictWriter(f,fieldnames=list(results[0]),lineterminator='\n');out.writeheader();out.writerows(results)
        (dest/'accuracy.pending').replace(dest/'accuracy.csv');print(bank,c,'completed',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('bank',choices=('byol','simclr','imagenet50'));run(cli.parse_args().bank)
