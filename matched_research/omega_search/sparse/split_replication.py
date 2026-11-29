"""Frozen native vs split-committee broadcast JS on six independent symmetric noise draws."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from deep_al.vast_noisy.herding_js_followup20261120 import worker

from prepare import ORIGINAL, PROJECTS, ROOT
from run import SOURCE, load_source
from selector import Continuation

STUDY = ROOT/'split_replication'
HUMAN = PROJECTS/'cifar100n_expansion_20261129'
TASK = dict(weight='broadcast_js',broadcast='both',rounds=3)


def score(method,graph,history,labels,split):
    if method=='broadcast_js':
        return worker.core.acquisition_weights(graph,history,labels,100,TASK)[0]
    return split.weights(graph,history,labels,100,{'method':'split_js'})[0]


def validate(condition,graph,split,plan,pool,matrix,first):
    noise = plan['noises'][condition]
    for arm in ('broadcast_js','split_js'):
        native = arm=='broadcast_js'
        archive = (ORIGINAL/'trajectories'/f'{condition}_broadcast_js'/'query_05.npz' if native
                   else ROOT/'results'/f'{condition}_split_js'/'query_0500.npz')
        with np.load(archive) as q:
            history=q['previous_local_rows' if native else 'previous']
            recorded=q['local_indices' if native else 'chosen']
            np.testing.assert_array_equal(history[:100],first)
            oracle=worker.AcquiredOracle(noise['observed_path'], pool, noise['observed_sha256'])
            w=score(arm,graph,history,oracle.query(pool[history]),split)
            if native:
                np.testing.assert_array_equal(w,q['weights'])
            state=Continuation(ROOT/'cache')
            for i in history[100:]:
                state.add(i)
            recovered,gains=state.query(w)
            np.testing.assert_array_equal(recovered,recorded)
            if native:
                np.testing.assert_allclose(gains/(len(pool)-len(history)),q['marginal_gains'],rtol=2e-12,atol=1e-15)
            else:
                dense,dense_gains=worker.study.query(matrix,history,w)
                np.testing.assert_array_equal(recovered,dense)
                np.testing.assert_allclose(gains/(len(pool)-len(history)),dense_gains,rtol=2e-12,atol=1e-15)
    (STUDY/f'verified_{condition}.json').write_text(json.dumps(dict(condition=condition,history=400,end=500,
                                raw_native_weights_exact=True,raw_order_exact=True,split_dense_order_exact=True)))


def read_csv(file):
    with file.open() as stream:
        return list(csv.DictReader(stream))


def run_arm(folder,seed,condition,arm,noise,pool,first,graph,split,z,test,truth):
    file=folder/(arm+'.csv')
    if file.is_file():
        saved=read_csv(file)
        if len(saved)==20 and all(r['annotation_sha256']==noise['observed_sha256'] for r in saved):
            return saved
    oracle=worker.AcquiredOracle(noise['observed_path'],pool,noise['observed_sha256'])
    state=Continuation(ROOT/'cache')
    history=first.copy()
    observed=oracle.query(pool[first])
    rows=[]
    for b in range(100,2001,100):
        if b>100:
            chosen,_=state.query(score(arm,graph,history,observed,split))
            history=np.r_[history,chosen]
            observed=np.r_[observed,oracle.query(pool[chosen])]
        pred,_=worker.evaluate.one_nn(z[history],observed,test,device='cpu')
        rows.append(dict(seed=seed,condition=condition,method=arm,budget=b,one_nn=100*np.mean(pred==truth),
                         annotation_sha256=noise['observed_sha256'],membership_key=worker.study.membership_key(pool[history],observed)))
    write_csv(file,rows)
    np.save(folder/(arm+'_order.npy'),pool[history])
    print(seed,condition,arm,'complete',flush=True)
    return rows


def write_csv(file,rows):
    tmp=file.with_suffix('.tmp')
    with tmp.open('w',newline='') as stream:
        writer=csv.DictWriter(stream, fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(file)


def run(index):
    seed=20261215+index
    sys.path.insert(0,str(SOURCE/'disagreement'))
    split=load_source('split_fixed_scores',SOURCE/'disagreement/run.py')
    plan=worker.reference.checked_plan(ORIGINAL)
    arrays,pool,_=worker.reference.load_data(ORIGINAL,plan)
    provenance=json.loads((ORIGINAL/'inputs/provenance.json').read_text())
    clean=np.load(provenance['files']['train.labels'])
    np.testing.assert_array_equal(clean,np.load(HUMAN/'inputs/clean.npy'))
    if worker.adapters.manifests.file_hash(provenance['files']['test.labels'])!=provenance['sha256']['test.labels']:
        raise ValueError('Clean test labels changed')
    truth=np.load(provenance['files']['test.labels'])
    graph=worker.geometry.load(plan['geometry'],'teacher')
    matrix=worker.reference.similarity(plan)
    first=np.load(ROOT/'cache/first.npy')
    STUDY.mkdir(exist_ok=True)
    validate(('sym30','sym50')[index],graph,split,plan,pool,matrix,first)
    if not json.loads((ROOT/'verified.json').read_text())['matched']:
        raise ValueError('Missing verifier receipt')
    z=worker.adapters.unit_features(arrays['train.features'][pool])
    test=worker.adapters.unit_features(arrays['test.features'])
    root=ROOT/'fresh_symmetric_45000'/str(seed)
    info=json.loads((root/'inputs.json').read_text())
    if (info['seed']!=seed or info['rows']!=45000 or
            info['eligible_training_rows_sha256']!=hashlib.sha256(pool.tobytes()).hexdigest()):
        raise ValueError('Fresh pool differs')
    for c in ('sym30','sym40','sym50'):
        noise=info['labels'][c]
        folder=STUDY/str(seed)/c
        folder.mkdir(parents=True,exist_ok=True)
        arms={m:run_arm(folder,seed,c,m,noise,pool,first,graph,split,z,test,truth)
              for m in ('broadcast_js','split_js')}
        for m in ('maxherding','risk_only'):
            arms[m]=read_csv(root/f'{c}_{m}'/'metrics.csv')
        paired(folder/'paired.csv',seed,c,arms)
    # Fixed controls are shared by both noise-draw seeds. Replay their exact JS arms once.
    c=('clean','cifar100n')[index]
    fixed=(plan if c=='clean' else worker.reference.checked_plan(HUMAN/'herding/js'))
    noise=fixed['noises'][c]
    folder=STUDY/'fixed'/c
    folder.mkdir(parents=True,exist_ok=True)
    arms={m:run_arm(folder,'fixed',c,m,noise,pool,first,graph,split,z,test,truth) for m in ('broadcast_js','split_js')}
    known=read_csv(ROOT/'results'/f'{c}_split_js'/'metrics.csv')
    assert [r['membership_key'] for r in known] == [r['membership_key'] for r in arms['split_js']]
    arms['risk_only']=read_csv(ROOT/'results'/f'{c}_risk_only'/'metrics.csv')
    native=Path(fixed['reference_root'])/'trajectories'/f'{c}_maxherding'
    arms['maxherding']=[]
    for b in range(100,2001,100):
        r=json.loads((native/f'budget_{b:04d}'/'metrics.json').read_text())
        arms['maxherding'].append(dict(budget=b,one_nn=r['accuracy_1nn_percent'],membership_key=r['membership_key'],
                                       annotation_sha256=noise['observed_sha256']))
    paired(folder/'paired.csv','fixed',c,arms)


def paired(file,seed,c,arms):
    rows=[]
    if set(len(v) for v in arms.values())!={20} or len({v[0]['membership_key'] for v in arms.values()})!=1:
        raise ValueError('Incomplete or different initial population')
    for i,b in enumerate(range(100,2001,100)):
        items={m:vals[i] for m,vals in arms.items()}
        if {int(v['budget']) for v in items.values()}!={b} or len({v['annotation_sha256'] for v in items.values()})!=1:
            raise ValueError('Unpaired comparison')
        acc={m:round(float(v['one_nn']),4) for m,v in items.items()}
        delta={'vs_'+m+'_pp':round(acc['split_js']-acc[m],4) for m in ('broadcast_js','maxherding','risk_only')}
        rows.append(dict(seed=seed,condition=c,budget=b,**acc,**delta,annotation_sha256=items['split_js']['annotation_sha256']))
    write_csv(file,rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('index',choices=(0,1),type=int)
    run(p.parse_args().index)
