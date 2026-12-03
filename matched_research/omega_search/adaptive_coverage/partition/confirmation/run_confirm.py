"""Matched native MLP on the unchanged geometric partition-population selection."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

import run as partition
from snapshot_io import use_copied_inputs

ROOT=Path(__file__).resolve().parent
P=partition.P
NATIVE=partition.worker
METHOD='partition_population'
ORIGINAL=partition.ROOT
FRESH=P/'cifar100_asym40_confirmation_20261202'
FIVE=P/'cifar100_radius_confirmation_20261203'
SEEDS=(20261231,20270101)
HEADS=(101,202)
EXTRA=('asym20','asym30','asym50','cifar100n')
TASKS=[('primary',s,'asym40') for s in SEEDS]+[('five',h,c) for h in HEADS for c in EXTRA]
POP=ORIGINAL/'acquisitions/runs/clean'/METHOD/'history.npz'


def roots(kind,seed):
    return (FRESH if kind=='primary' else FIVE)/str(seed),ROOT/kind/str(seed)


def prepare():
    partition.heads.verify_inputs()
    for kind,seed in dict.fromkeys((a,b) for a,b,_ in TASKS):
        source,dest=roots(kind,seed)
        dest.mkdir(parents=True,exist_ok=True)
        if not (dest/'inputs').exists():
            (dest/'inputs').symlink_to(source/'inputs',target_is_directory=True)
        np.testing.assert_array_equal(np.load(source/'inputs/eligible.npy'),np.load(ORIGINAL/'inputs/eligible.npy'))
        original=NATIVE.checked_plan(source)
        original['tasks']=[dict(id=f'{c}_{METHOD}',method=METHOD,condition=c,noise_rate=original['noises'][c]['requested_rate'],
                                noise_type=original['noises'][c]['type']) for a,b,c in TASKS if (a,b)==(kind,seed)]
        original['methods']=[METHOD]
        original['requested_evaluations']=len(original['tasks'])*(20 if kind=='primary' else 5)
        NATIVE.write(dest/'plan.json',original)


def purchased_rows(eligible):
    with np.load(POP) as h:
        rows=h['global_rows']
        np.testing.assert_array_equal(eligible[h['local_indices']],rows)
        if rows.shape!=(2000,) or len(np.unique(rows))!=2000:
            raise ValueError('Population-share acquisition order changed')
    with np.load(ORIGINAL/'acquisitions/runs/cifar100n'/METHOD/'history.npz') as h:
        np.testing.assert_array_equal(rows,h['global_rows'])
    return rows


def fit(i, only_nn=False, original_first=None):
    kind,seed,c=TASKS[i]
    source,root=roots(kind,seed)
    plan=NATIVE.checked_plan(root)
    arrays,eligible,cfg=NATIVE.load_data(root,plan)
    head=0 if kind=='primary' else seed
    if cfg.RNG_SEED!=head or plan['epochs']!=300 or plan['validation_count']!=5000:
        raise ValueError('Head seed, validation split, or training epochs differ')
    use_copied_inputs(NATIVE.evaluate.inputs)
    rows=purchased_rows(eligible)
    noise=plan['noises'][c]
    if c=='cifar100n' and noise['observed_sha256']!='fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319':
        raise ValueError('Wrong official human observations')
    observed=NATIVE.AcquiredOracle(noise['observed_path'],eligible,noise['observed_sha256']).query(rows)
    task=next(t for t in plan['tasks'] if t['condition']==c)
    if kind=='primary':
        prior={}
        if original_first is None:
            expected=source/'trajectories/asym40_maxherding/budget_0100'
            m=NATIVE.source.read(expected/'metrics.json')
            key=NATIVE.study.membership_key(rows[:100],observed[:100])
            if m['membership_key']!=key:
                raise ValueError('Fresh first 100 purchased observations differ')
            prior={key:str(expected/'classifier/result.json')}
        else:
            np.testing.assert_array_equal(rows[:100], original_first)
        budgets=range(100,2001,100)
    else:
        prior={}
        budgets=(400,800,1200,1600,2000)
    truth=np.load(NATIVE.source.read(root/'inputs/provenance.json')['files']['test.labels'])
    train=NATIVE.a.unit_features(arrays['train.features'][rows])
    test=NATIVE.a.unit_features(arrays['test.features'])
    folder=root/'trajectories'/task['id']
    folder.mkdir(parents=True,exist_ok=True)
    output=[]
    for b in budgets:
        x,y=rows[:b],observed[:b]
        nearest=NATIVE.evaluate.one_nn(train[:b],y,test,device='cpu')[0]
        nn=100*np.mean(nearest==truth)
        key=NATIVE.study.membership_key(x,y)
        draw=seed if kind=='primary' else noise['draw']
        row=dict(condition=c,method=METHOD,budget=b,seed=head,one_nn=nn,membership_key=key,
                 annotation_sha256=noise['observed_sha256'],noise_draw=draw,scope=kind)
        if not only_nn:
            with NATIVE.lock(root/'locks'/f'{c}_{b}.lock'):
                record=NATIVE.evaluate.checkpoint(root,folder/f'budget_{b:04d}',plan,task,arrays,x,y,eligible[~np.isin(eligible,x)],prior)
            if (record['membership_key']!=key or record['full_test_count']!=10000
                    or abs(nn-record['accuracy_1nn_percent'])>.021
                    or torch.load(record['classifier_checkpoint'],map_location='cpu',weights_only=True)['seed']!=head):
                raise ValueError('Readout, membership, model seed or clean-test size mismatch')
            row.update(mlp=record['classifier_accuracy_percent'],one_nn=record['accuracy_1nn_percent'])
        output.append(row)
    target=root/(f'{c}_one_nn.csv' if only_nn else f'{c}.csv')
    tmp=target.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(output[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(output)
    tmp.replace(target)
    print(kind,seed,c,len(output),'full-test native checkpoints',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare',*map(str,range(len(TASKS)))])
    p.add_argument('--one-nn',action='store_true')
    a=p.parse_args()
    prepare() if a.action=='prepare' else fit(int(a.action),a.one_nn)
