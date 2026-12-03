"""Evaluate the same feature-only policies in two fixed 5k pools with independent noise."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

from partition import spherical_kmeans, target_weights

HERE = Path(__file__).resolve().parent
OMEGA = HERE.parents[1]
ARCHIVED = OMEGA/'backup_consensus/replication'
sys.path.insert(0, str(OMEGA/'unit_risk'))
from replicate import make_provider
from pilot_gain import digest, NATIVE_GEOMETRY
from pilot import load_inputs


def run(bank, archive, human, seed, static=False):
    pinned=json.loads((bank/'inputs.json').read_text())
    for key,sha in pinned['bank_sha256'].items():
        if hashlib.sha256((bank/f'{key}.npy').read_bytes()).hexdigest()!=sha:
            raise ValueError(f'Changed feature bank {key}')
    fixed=json.loads((OMEGA.parent/'human_grid/annotation_manifest.json').read_text())
    for key in ('human','clean'):
        if hashlib.sha256((human/f'{key}.npy').read_bytes()).hexdigest()!=fixed[key+'_sha256']:
            raise ValueError(f'Changed official human input {key}')
    train,test,truth,obs=load_inputs(bank,archive,human)
    with tempfile.TemporaryDirectory() as td:
        meta=Path(td)/'draws.json'
        obs.update(make_provider(bank,archive,seed,meta)(obs['clean']))
        if json.loads(meta.read_text())!=json.loads((ARCHIVED/f'replicate_{seed}.json').read_text()):
            raise ValueError('Noise provider disagrees with archived controls')
    geometry=archive/'geometry.py'
    if hashlib.sha256(geometry.read_bytes()).hexdigest()!=NATIVE_GEOMETRY:
        raise ValueError('Original native selector changed')
    spec=importlib.util.spec_from_file_location('native_geometry',geometry)
    native=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    pool=np.sort(np.random.default_rng(seed).choice(np.load(archive/'inputs/eligible.npy'),5000,replace=False))
    z=train[pool]
    sim=np.exp(-np.maximum(0.,2-2*(z @ z.T)))
    np.fill_diagonal(sim,1.)
    test_sim=test @ z.T
    groups,_,_=spherical_kmeans(z)
    first,_=native.dense_select(sim, [], None, 100, np.ones(len(pool)))
    refs=pd.read_csv(ARCHIVED/f'replicate_{seed}.csv')
    controls=refs[refs.method.isin(['maxherding','bootstrap'])]
    if set(controls.pool_sha256)!={digest(pool)} or set(controls[controls.budget.eq(100)].acquired_order_sha256)!={digest(pool[first])}:
        raise ValueError('Mismatched candidate pool or warm start')
    rows=[]
    methods = ('partition_static',) if static else ('partition_population','partition_uniform')
    for method in methods:
        history=first.copy()
        for budget in range(100,2001,100):
            if budget>100:
                selected,_=native.dense_select(sim,history,None,100,target_weights(groups,history,method))
                history=np.r_[history,selected]
            nearest=pool[history[np.argmax(test_sim[:,history],axis=1)]]
            for c,y in obs.items():
                rows.append(dict(pool_seed=seed,method=method,condition=c,budget=budget,
                                 one_nn=100*np.mean(y[nearest]==truth),pool_sha256=digest(pool),acquired_order_sha256=digest(pool[history])))
    candidates=pd.DataFrame(rows)
    pairs=pd.concat([candidates,controls]).pivot(index=['pool_seed','pool_sha256','condition','budget'],columns='method',values='one_nn')
    if len(pairs)!=200 or pairs.isna().any().any() or pairs.xs(100,level='budget').round(8).nunique(axis=1).gt(1).any():
        raise ValueError('Incomplete paired experiment')
    study = 'static' if static else 'small'
    pairs.reset_index().to_csv(HERE/f'{study}_{seed}.csv',index=False,float_format='%.2f')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('bank','archive','human'):
        p.add_argument(key,type=Path)
    p.add_argument('seed',type=int,choices=[20261221,20261222])
    p.add_argument('--static', action='store_true')
    args=p.parse_args()
    run(args.bank,args.archive,args.human,args.seed,args.static)
