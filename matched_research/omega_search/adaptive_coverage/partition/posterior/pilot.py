"""Prospective 5k Dirichlet ablation, paired to both count-only controls and Max/1+u."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
PART=HERE.parent
OMEGA=PART.parents[1]
# Resolve local probabilities before importing the existing pilot's separate weights.py.
spec=importlib.util.spec_from_file_location('dirichlet_weights',HERE/'weights.py')
dw=importlib.util.module_from_spec(spec)
spec.loader.exec_module(dw)
sys.path.insert(0,str(PART))
sys.path.insert(0,str(OMEGA/'weights'))
from partition import spherical_kmeans
from weights import target_weights as bootstrap
sys.path.insert(0,str(OMEGA/'unit_risk'))
from replicate import make_provider
from pilot_gain import digest,NATIVE_GEOMETRY
from pilot import load_inputs

METHODS=('maxherding','bootstrap',*dw.METHODS)
SEEDS=(20270106,20270109)


def run(bank, archive, human, seed):
    pinned=json.loads((bank/'inputs.json').read_text())
    for key,sha in pinned['bank_sha256'].items():
        if hashlib.sha256((bank/f'{key}.npy').read_bytes()).hexdigest()!=sha:
            raise ValueError(key)
    manifest=json.loads((OMEGA.parent/'human_grid/annotation_manifest.json').read_text())
    for key in ('human','clean'):
        if hashlib.sha256((human/f'{key}.npy').read_bytes()).hexdigest()!=manifest[key+'_sha256']:
            raise ValueError('Unexpected human inputs')
    train,test,truth,answers=load_inputs(bank,archive,human)
    answers.update(make_provider(bank,archive,seed,HERE/f'draws_{seed}.json')(answers['clean']))
    if hashlib.sha256((archive/'geometry.py').read_bytes()).hexdigest()!=NATIVE_GEOMETRY:
        raise ValueError('Different native selector')
    spec=importlib.util.spec_from_file_location('native_geometry',archive/'geometry.py')
    native=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    pool=np.sort(np.random.default_rng(seed).choice(np.load(archive/'inputs/eligible.npy'),5000,replace=False))
    z=train[pool]; groups,_,_=spherical_kmeans(z)
    similarity=np.exp(-np.maximum(0.,2-2*(z @ z.T)));np.fill_diagonal(similarity,1.)
    test_sim=test @ z.T
    uniform,_=native.dense_select(similarity,[],None,2000,np.ones(len(z)))
    pool_hash=digest(pool)
    scores=[]
    for method in METHODS:
        blind = method=='maxherding' or method.startswith('count')
        for condition,observations in (list(answers.items())[:1] if blind else answers.items()):
            h=uniform[:100].copy()
            for b in range(100,2001,100):
                if method=='maxherding':
                    h=uniform[:b]
                elif b>100:
                    y=observations[pool[h]]
                    if method=='bootstrap':
                        w=bootstrap(similarity,h,y,'bootstrap')
                    else:
                        w=dw.posterior_weights(groups,h,y,method)
                    added,_=native.dense_select(similarity,h,None,100,w)
                    h=np.r_[h,added]
                closest=pool[h[test_sim[:,h].argmax(axis=1)]]
                key=digest(pool[h])
                for c,y in (answers.items() if blind else [(condition,observations)]):
                    scores.append(dict(seed=seed,pool_sha256=pool_hash,method=method,condition=c,budget=b,
                                       one_nn=100*np.mean(y[closest]==truth),acquired_order_sha256=key))
            print(seed,method,condition,flush=True)
    frame=pd.DataFrame(scores)
    if len(frame)!=1200 or frame.groupby(['method','condition']).budget.nunique().ne(20).any():
        raise ValueError('Incomplete pilot')
    first=frame.query('budget==100')
    if first.acquired_order_sha256.nunique()!=1 or first.groupby('condition').one_nn.nunique().ne(1).any():
        raise ValueError('Unmatched warm start')
    frame.to_csv(HERE/f'accuracy_{seed}.csv',index=False,float_format='%.2f')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('bank','archive','human'):
        p.add_argument(arg,type=Path)
    p.add_argument('seed',type=int,choices=SEEDS)
    a=p.parse_args()
    run(a.bank,a.archive,a.human,a.seed)
