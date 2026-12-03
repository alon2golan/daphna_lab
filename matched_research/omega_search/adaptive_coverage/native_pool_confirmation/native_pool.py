"""Seed-zero native all-purchased-label head on five archived 40k acquisition arms."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from deep_al.vast_noisy.herding20261119 import worker
from snapshot_io import use_copied_inputs

ROOT=Path(__file__).resolve().parent
P=ROOT.parent
GRID=P/'cifar100_grid_fill_20261201'
FOLDS=P/'cifar100_radius_confirmation_20261203'
BASE=P/'cifar100_support_pool_confirm_20261203'
UNCERTAIN=P/'cifar100_uncertain_support_pool_20261203'
SPARSE=P/'cifar100_broadcast_margin_20261129/sparse/replication_40000'
HUMAN=P/'cifar100n_expansion_20261129/inputs'
METHODS=('maxherding','bootstrap','uncovered_support','outer_bootstrap_support','uherding')
CASES=('clean','cifar100n','sym20','sym30','sym40','sym50','asym20','asym30','asym40','asym50')
POOLS=((20261207,101),(20261208,202))
BUDGETS=(400,800,1200,1600,2000)
TASKS=[(seed,c,m) for seed,_ in POOLS for c in CASES for m in METHODS]
hash_file=worker.a.manifests.file_hash


def history(pool,condition,method,plan):
    if method in ('outer_bootstrap_support','inner_bootstrap_support'):
        origin=UNCERTAIN/'candidate'
    elif method=='uherding':
        origin=UNCERTAIN/'uherding'
    else:
        origin=BASE
    folder=origin/str(pool)/condition
    order=(folder.parent if method in ('maxherding','uncovered_support') else folder)/method/'order.npz'
    eligible=np.load(ROOT/str(pool)/'inputs/eligible.npy')
    stock=SPARSE/str(pool)
    with np.load(order) as data:
        rows,local=data['rows'],data['local']
    if local.shape!=(2000,) or local.min()<0 or local.max()>=40000 or np.unique(rows).size!=2000:
        raise ValueError(f'Invalid archived order {order}')
    np.testing.assert_array_equal(rows,eligible[local])
    np.testing.assert_array_equal(local[:100],np.load(stock/'cache/first.npy'))
    noise=plan['noises'][condition]
    labels=worker.AcquiredOracle(noise['observed_path'],eligible,noise['observed_sha256']).query(rows)
    with (folder/'metrics.csv').open() as stream:
        saved={int(r['budget']):r for r in csv.DictReader(stream) if r['method']==method}
    if set(saved)!=set(range(100,2001,100)):
        raise ValueError('Incomplete original 1NN history')
    for b,r in saved.items():
        if (r['annotation_sha256'],r['membership_key'],int(r['pool_seed']),r['condition'])!=(
                noise['observed_sha256'],worker.study.membership_key(rows[:b],labels[:b]),pool,condition):
            raise ValueError(f'Archived acquisition membership mismatch at {pool} {condition} {method} {b}')
    return eligible,rows,labels,saved


def prepare():
    original=worker.checked_plan(GRID)
    provenance=worker.source.read(GRID/'inputs/provenance.json')
    train_path=Path(provenance['files']['train.labels'])
    if hash_file(train_path)!=provenance['sha256']['train.labels'] or hash_file(HUMAN/'human.npy')!='fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319':
        raise ValueError('Clean labels or official CIFAR-100N vector changed')
    np.testing.assert_array_equal(np.load(train_path),np.load(HUMAN/'clean.npy'))
    validation=np.load(GRID/'inputs/partitions/validation_indices.npy')
    all_rows=np.load(GRID/'inputs/eligible.npy')
    pools=[]
    for seed,fold in POOLS:
        dest=ROOT/str(seed)
        inp=dest/'inputs'
        inp.mkdir(parents=True,exist_ok=True)
        source=worker.checked_plan(FOLDS/str(fold))
        pool_file=SPARSE/str(seed)/'eligible_training_rows.npy'
        rows=np.load(pool_file)
        meta=worker.source.read(SPARSE/str(seed)/'inputs.json')
        if (len(rows)!=40000 or np.unique(rows).size!=40000 or np.intersect1d(rows,validation).size
                or not np.isin(rows,all_rows).all() or len(validation)!=5000
                or hashlib.sha256(rows.tobytes()).hexdigest()!=meta['eligible_training_rows_sha256']):
            raise ValueError('Wrong 40k draw or validation split')
        pools.append(rows)
        for file in (GRID/'inputs').iterdir():
            link=inp/file.name
            if not link.exists():
                link.symlink_to(pool_file if file.name=='eligible.npy' else file,target_is_directory=file.is_dir())
        # Geometry belongs to the acquisition archives. This runner reads only immutable purchases.
        plan=dict(original,eligible_count=40000,pool_seed=seed,noise_fold=fold,budgets=list(BUDGETS),methods=list(METHODS),
                  noises=source['noises'],requested_evaluations=len(CASES)*len(METHODS)*len(BUDGETS))
        plan['input_sha256']=dict(original['input_sha256'],**{'eligible.npy':hash_file(pool_file)})
        plan['tasks']=[dict(id=f'{c}_{m}',condition=c,method=m,noise_type=plan['noises'][c]['type'],
                            noise_rate=plan['noises'][c]['requested_rate']) for c in CASES for m in METHODS]
        if plan['noises']['cifar100n']['observed_sha256']!=hash_file(HUMAN/'human.npy') or plan['seed']!=0 or plan['epochs']!=300:
            raise ValueError('Unmatched annotation or native training design')
        worker.write(dest/'plan.json',plan)
        worker.checked_plan(dest)
    if np.intersect1d(*pools).size!=35576:
        raise ValueError('Subpool overlap changed')


def protocol(root):
    plan=worker.checked_plan(root)
    data=worker.source.read(root/'inputs/provenance.json')
    cfg=worker.a.configuration(epochs=plan['epochs'])
    cfg.merge_from_file(str(root/'inputs/config.yaml'))
    if cfg.RNG_SEED!=0 or cfg.OPTIM.MAX_EPOCH!=300:
        raise ValueError('Different classifier training configuration')
    pre=plan['preflight']
    return dict(protocol='submission20261019',configuration=cfg.dump(),code=pre['code']['code_sha256'],
                reference=pre['reference']['manifest_sha256'],inputs={k:data['sha256'][k] for k in worker.inputs.FEATURE_FILES},
                validation_rows=plan['input_sha256']['partitions/validation_indices.npy'],
                validation_labels=plan['input_sha256']['validation_labels.npy'],reporting_test_labels_sha256=data['sha256']['test.labels'],
                device='cuda',torch=str(torch.__version__))


def training_key(settings, rows, labels):
    digest=hashlib.sha256(json.dumps(settings,sort_keys=True).encode())
    order=np.argsort(rows)
    # Original observed_ce has all hard memberships and no soft targets.
    for x in (rows.astype(np.int64),rows[order].astype(np.int64),labels[order].astype(np.int64),
              np.empty(0,np.int64),np.empty((0,100),np.float32),np.empty(0,np.float32)):
        x=np.ascontiguousarray(x)
        digest.update(str((x.shape,str(x.dtype))).encode())
        digest.update(memoryview(x))
    return digest.hexdigest()


def cache_locations():
    # Each native trainer uses <study>/model_cache, plus a small number of original legacy locations.
    paths=set()
    skip={'inputs','trajectories','runs','source','results','parts','acquisitions','round0','geometry',
          'runtime_deps','data','logs','artifacts','models','history_locks','nn_cache','fit_locks',
          'replication_40000','partitions','__pycache__','output','outputs','locks','wandb'}
    queue=[(p,0) for p in P.iterdir() if p!=ROOT and p.is_dir() and p.name.startswith(('cifar','vast'))]
    while queue:
        parent,depth=queue.pop()
        with os.scandir(parent) as entries:
            for entry in entries:
                if entry.name.startswith('.') or not entry.is_dir(follow_symlinks=False):
                    continue
                path=Path(entry.path)
                if entry.name in ('model_cache','training_cache') or (parent.name=='cache' and entry.name=='models'):
                    paths.add(path)
                elif depth<3 and entry.name not in skip and not entry.name.startswith(('budget_','calibration_','inputs_')):
                    queue.append((path,depth+1))
    return sorted(paths)


def audit(tag):
    source=P/'cifar100_partition_weights_20261203/static_ablation'
    known=worker.source.read(source/'trajectories/asym20_partition_static/budget_0100/metrics.json')
    settings=protocol(ROOT/str(POOLS[0][0]))
    with np.load(source/'acquisitions/runs/asym20/partition_static/history.npz') as a:
        if training_key(settings,a['global_rows'][:100],a['observed_labels'][:100])!=known['classifier_training_key']:
            raise ValueError('Exact cache-key reconstruction failed on a known native head')
    wanted={}
    plans={seed:worker.checked_plan(ROOT/str(seed)) for seed,_ in POOLS}
    for seed,c,m in TASKS:
        if (m=='uherding')!=(tag=='u'):
            continue
        _,rows,labels,_=history(seed,c,m,plans[seed])
        for b in BUDGETS:
            key=training_key(settings,rows[:b],labels[:b])
            wanted[key]=worker.study.membership_key(rows[:b],labels[:b])
    locations=cache_locations()
    hits={}
    for parent in locations:
        for entry in parent.iterdir():
            if entry.name not in wanted or not (entry/'result.json').exists():
                continue
            result=worker.source.read(entry/'result.json')
            if (worker.source.read(entry/'protocol.json')!=settings or result['training_key']!=entry.name
                    or hash_file(entry/'best.pt')!=result['checkpoint_sha256']
                    or hash_file(entry/'test_predictions.npy')!=result['test_predictions_sha256']):
                raise ValueError(f'Invalid cross-study candidate cache {entry}')
            with np.load(entry/'membership.npz') as a:
                rows=a['indices']
                if a['soft'].any() or a['hard'].sum()!=len(rows) or not a['hard'][rows].all() or worker.study.membership_key(rows,a['labels'][rows])!=wanted[entry.name]:
                    raise ValueError('Cross-study native cache belongs to a different ordered membership')
            hits[wanted[entry.name]]=str(entry/'result.json')
    worker.write(ROOT/f'prior_{tag}.json',hits)
    worker.write(ROOT/f'audit_{tag}.json',dict(distinct_training_keys=len(wanted),exact_prior_fits=len(hits),
                 verified_protocol_sha256=hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest(),
                 indexed_cache_roots=[str(p.relative_to(P)) for p in locations]))
    print(tag,len(wanted),'requested unique exact heads;',len(hits),'reusable native fits in',len(locations),'model caches',flush=True)


def fit(index):
    pool,c,arm=TASKS[index]
    root=ROOT/str(pool)
    plan=worker.checked_plan(root)
    arrays,checked_rows,cfg=worker.load_data(root,plan)
    eligible,rows,labels,saved=history(pool,c,arm,plan)
    np.testing.assert_array_equal(checked_rows,eligible)
    settings=protocol(root)
    prior=worker.source.read(ROOT/('prior_u.json' if arm=='uherding' else 'prior_main.json'))
    task=next(t for t in plan['tasks'] if t['id']==f'{c}_{arm}')
    folder=root/'trajectories'/task['id']
    use_copied_inputs(worker.evaluate.inputs)
    nearest=[]
    for b in BUDGETS:
        chosen,observed=rows[:b],labels[:b]
        key=worker.study.membership_key(chosen,observed)
        expected=training_key(settings,chosen,observed)
        with worker.lock(root/'membership_locks'/f'{key}.lock'):
            r=worker.evaluate.checkpoint(root,folder/f'budget_{b:04d}',plan,task,arrays,chosen,observed,
                                          eligible[~np.isin(eligible,chosen)],prior)
        if (r['membership_key']!=key or r['classifier_training_key']!=expected
                or abs(r['accuracy_1nn_percent']-float(saved[b]['one_nn']))>.021 or r['full_test_count']!=10000
                or torch.load(r['classifier_checkpoint'],map_location='cpu',weights_only=True)['seed']!=0
                or worker.source.read(Path(r['classifier_checkpoint']).parent/'protocol.json')!=settings):
            raise ValueError('Wrong ordered targets, native model, test set or seed')
        nearest.append(dict(pool_seed=pool,seed=0,noise_draw=plan['noises'][c]['draw'],condition=c,method=arm,budget=b,
                            membership_key=key,annotation_sha256=plan['noises'][c]['observed_sha256'],training_key=expected,
                            one_nn=r['accuracy_1nn_percent'],mlp=r['classifier_accuracy_percent'],historical_cache=key in prior))
    output=folder/'native.csv'
    tmp=output.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(nearest[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(nearest)
    tmp.replace(output)
    print(pool,c,arm,'verified native checkpoints',len(nearest),flush=True)


def collect():
    out=[]
    for pool,c,arm in TASKS:
        path=ROOT/str(pool)/'trajectories'/f'{c}_{arm}'/'native.csv'
        if path.exists():
            with path.open() as s:
                out.extend(csv.DictReader(s))
    if out:
        path=ROOT/'accuracy.csv'
        with path.with_suffix('.tmp').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(out)
        path.with_suffix('.tmp').replace(path)
    print(len(out),'validated native 40k readouts',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','audit_main','audit_u','fit','collect'])
    p.add_argument('index',nargs='?',type=int)
    a=p.parse_args()
    if a.action=='prepare':
        prepare()
    elif a.action.startswith('audit_'):
        audit(a.action.split('_')[1])
    elif a.action=='fit':
        fit(a.index)
    else:
        collect()


if __name__=='__main__':
    main()
