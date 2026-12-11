"""Fixed label-free purchases and fresh observed-label classifier comparisons."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from maxhead import PROTO,P,t,read_order,write_csv,membership

BANKS=('byol','simclr','imagenet50')
DRAWS=(2026121201,2026121202)
RATES=('sym20','sym30','sym40','sym50')
METHODS=('maxherding','probcover','pc_calibrated','typiclust')
CORE=('maxherding','probcover','pc_calibrated')
CHECK=(200,400,800,1400)


def image_noise(clean,draw):
    rng=np.random.default_rng(draw);split=rng.permutation(len(clean));positions=rng.permutation(len(clean));offset=rng.integers(1,50,len(clean));answers={}
    for case in RATES:
        n=round(len(clean)*int(case[3:])/100);y=clean.copy();ix=positions[:n];y[ix]=(clean[ix]+offset[ix])%50
        assert (y!=clean).sum()==n;answers[case]=y
    return split,answers


def fixed_orders(bank,src,eligible):
    result={m:read_order(bank,src,'clean',m,eligible) for m in ('maxherding','probcover')}
    paths={'pc_calibrated':P/'covherding_balanced_coverage_20261211'/bank/'orders/pc_calibrated.npz',
        'typiclust':{'byol':P/'cifar100_partition_weights_20261203/published_typiclust/acquisitions/runs/clean/typiclust/history.npz',
                     'simclr':P/'prototype_paper_controls_20261211/simclr/typiclust.npz',
                     'imagenet50':P/'covherding_consensus_target_20261211/imagenet50/orders/released_typiclust.npz'}[bank]}
    for m,path in paths.items():
        with np.load(path) as h:
            ids=h['local' if 'local' in h else 'local_indices'][:1400]
            np.testing.assert_array_equal(eligible[ids],h['rows' if 'rows' in h else 'global_rows'][:1400]);result[m]=ids
    if bank=='imagenet50':np.testing.assert_array_equal(result['pc_calibrated'],result['probcover'])
    for ids in result.values():assert len(np.unique(ids))==len(ids)==1400 and ids.min()>=0 and ids.max()<len(eligible)
    return result


def link(path,source):
    if not path.exists():path.symlink_to(source.resolve(),target_is_directory=source.is_dir())
    assert path.resolve()==source.resolve()


def prepare(bank):
    from exploratory_nn import neighbors
    _,src,view,elig,ann,old_obs,truth=t.archive(bank);orig=t.original(False);orders=fixed_orders(bank,src,elig)
    ready=(ROOT.parent/'imagenet50/geometry' if bank=='imagenet50' else PROTO/'confirmation'/bank/'geometry');cert=t.read(ready/'manifest.json')
    maps={}
    for m in ('local','global'):
        paths=[ready/f'{m}_{s}.npy' for s in ('train','test')]; assert all(t.sha(p)==cert['files'][p.name] for p in paths)
        maps[m]=tuple(np.load(p,mmap_mode='r') for p in paths)
    x=np.load(view/'train_features.npy',mmap_mode='r');test=np.load(view/'test_features.npy',mmap_mode='r');mu=x.mean(axis=0)
    maps['simple']=(orig['unit'](x-mu),orig['unit'](test-mu))
    galleries={m:neighbors(x,test,ids) for m,ids in orders.items()}
    if bank=='imagenet50':
        clean=np.load(src/'inputs/bank/train_targets.npy');perm,old=image_noise(clean,0);cut=len(clean)//10
        np.testing.assert_array_equal(np.sort(perm[:cut]),np.load(src/'inputs/validation.npy'));np.testing.assert_array_equal(np.sort(perm[cut:]),elig)
        for c in RATES:np.testing.assert_array_equal(old[c],np.load(src/'inputs'/f'{c}.npy'))
    else:
        clean=np.load(t.read(src/'inputs/provenance.json')['files']['train.labels']);np.testing.assert_array_equal(clean,np.load(P/'cifar100n_expansion_20261129/inputs/clean.npy'))
    for d in DRAWS:
        out=ROOT/str(d)/bank;out.mkdir(parents=True,exist_ok=True); inputs=out/'inputs';noise_paths={};hashes={};counts={};records=[]
        if bank=='imagenet50':
            inputs.mkdir(exist_ok=True)
            for name in ('eligible.npy','validation.npy'):link(inputs/name,src/'inputs'/name)
            _,noise=image_noise(clean,d)
        else:
            link(inputs,src/'inputs');fresh_root=P/'prototype_fresh_draws_20261211'/str(d);frozen=t.read(fresh_root/bank/'inputs/inputs.json')['annotations']
        for c in RATES:
            if bank=='imagenet50':
                path=inputs/f'{c}.npy'
                if path.exists():np.testing.assert_array_equal(np.load(path),noise[c])
                else:np.save(path,noise[c]);
            else:path=fresh_root/f'{c}.npy'
            h=t.sha(path); y=np.load(path);assert h!=ann[c][1] and np.count_nonzero(y!=clean)==round(len(clean)*int(c[3:])/100)
            if bank!='imagenet50':assert h==frozen[c]['full_sha256'];np.testing.assert_array_equal(y[elig],np.load(fresh_root/bank/'inputs'/f'{c}.npy'))
            assert set(y)<=set(range(len(np.unique(truth))))
            local_y=y[elig];hashes[c]=h;noise_paths[c]=str(path);counts[c]=int(np.count_nonzero(y!=clean))
            for method,idx in orders.items():
                dest=out/'orders'/c;dest.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest/f'{method}.npz',local=idx,rows=elig[idx],known=local_y[idx])
            for step,b in enumerate(t.BUDGETS):
                ix=orders['maxherding'][:b];known=local_y[ix]
                row=dict(bank=bank,draw=d,condition=c,budget=b,seed=0,annotation_sha256=h,membership_key=membership(elig[ix],known),test_count=len(truth))
                for method,mp in maps.items():row[method]=100*np.mean(orig['predict'](*mp,ix,known,euclidean=method=='simple')==truth)
                for method,idx in galleries.items():row[method+'_one_nn']=100*np.mean(local_y[idx[step]]==truth)
                records.append(row)
        if bank=='imagenet50':(inputs/'annotation_hashes.json').write_text(json.dumps(hashes,indent=2))
        (out/'manifest.json').write_text(json.dumps(dict(bank=bank,draw=d,feature_sha256=t.sha(view/'train_features.npy'),test_sha256=t.sha(view/'test_targets.npy'),
            annotations=hashes,noise_paths=noise_paths,flips=counts,orders={m:hashlib.sha256(elig[a].astype('<i8').tobytes()).hexdigest() for m,a in orders.items()}),indent=2))
        write_csv(out/'readouts.csv',records)
        print(bank,d,len(records),'exact noise and cheap readouts',flush=True)


def fit(index, typiclust_only=False):
    from native import worker
    from snapshot_io import use_copied_inputs
    import grid
    tasks=[(bank,d,c,m) for d in DRAWS for c in RATES for bank in BANKS for m in CORE if not(bank=='imagenet50' and m=='pc_calibrated')]
    if typiclust_only:
        tasks=[(bank,d,c,"typiclust") for d in DRAWS for c in RATES for bank in BANKS]
    bank,d,c,m=tasks[index];root=ROOT/str(d)/bank;meta=t.read(root/'manifest.json');sha=meta['annotations'][c];noise=Path(meta['noise_paths'][c]);assert t.sha(noise)==sha
    src=P/'imagenet50_covsplit_20261208' if bank=='imagenet50' else P/'cifar100_covsplit_20261208'/bank
    elig=np.load(root/'inputs/eligible.npy');assert len(elig)==len(np.unique(elig))
    with np.load(root/'orders'/c/f'{m}.npz') as f:rows=f['rows'];known=f['known'];np.testing.assert_array_equal(elig[f['local']],rows)
    np.testing.assert_array_equal(np.load(noise)[rows],known);assert len(np.unique(rows))==1400
    if bank=='imagenet50':
        assert t.sha(Path(grid.__file__))=='9f9aadcc4bad3338be8570129f73fcd0f6488072c34f87fd5106ac47040d3be8'
        source=Path(grid.__file__).read_text();old='assert len(rows) == 2000 or';assert source.count(old)==1
        ns=dict(grid.__dict__);exec(compile(source.replace(old,'assert len(rows) == 1400 or'),grid.__file__,'exec'),ns)
        ns.update(ROOT=root,INPUT=root/'inputs',task=lambda i:(c,m),BUDGETS=CHECK);ns['fit'](0)
        with (root/'trajectories'/f'{c}_{m}'/'accuracy.csv').open() as f: result=[dict(r,bank=bank,draw=d) for r in csv.DictReader(f)]
    else:
        plan=worker.checked_plan(src);use_copied_inputs(worker.evaluate.inputs);arrays,base,cfg=worker.load_data(src,plan);np.testing.assert_array_equal(base,elig)
        assert cfg.OPTIM.MAX_EPOCH==300 and cfg.RNG_SEED==0
        snap=worker.evaluate.inputs.snapshot
        def accurate_metadata(*args,**kwargs):
            target=snap(*args,**kwargs);file=target/'preparation.json';info=t.read(file)
            if info['noise_seed']!=d:info['noise_seed']=d;worker.write(file,info)
            return target
        worker.evaluate.inputs.snapshot=accurate_metadata
        desc=plan['noises'][c];task=dict(id=f'{c}_{m}',method=m,condition=c,noise_type=desc['type'],noise_rate=desc['requested_rate']);result=[]
        for b in CHECK:
            chosen=rows[:b];y=known[:b];key=worker.study.membership_key(chosen,y)
            with worker.lock(root/'fit_locks'/f'{key}.lock'):
                r=worker.evaluate.checkpoint(root,root/'trajectories'/f'{c}_{m}'/f'budget_{b:04d}',plan,task,arrays,chosen,y,elig[~np.isin(elig,chosen)],{})
            assert r['membership_key']==key and r['full_test_count']==10000
            result.append(dict(bank=bank,draw=d,method=m,condition=c,budget=b,seed=0,annotation_sha256=sha,membership_key=key,mlp=r['classifier_accuracy_percent'],one_nn=r['accuracy_1nn_percent'],test_count=10000))
    assert [int(r['budget']) for r in result]==list(CHECK)
    for r,b in zip(result,CHECK):assert r['membership_key']==membership(rows[:b],known[:b]) and r['annotation_sha256']==sha
    out=root/('native_typiclust' if typiclust_only else 'native');out.mkdir(exist_ok=True);write_csv(out/f'{c}_{m}.csv',result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','fit','typiclust']);p.add_argument('argument');a=p.parse_args()
    prepare(a.argument) if a.stage=='prepare' else fit(int(a.argument),typiclust_only=a.stage=="typiclust")
