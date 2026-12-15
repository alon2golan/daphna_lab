"""Use the original author graph, split and protected-label protocol for frozen feature banks."""
from pathlib import Path
import json, sys, os, hashlib
import numpy as np
import scipy.sparse as sp
from common import P, BANKS, checked, arr, digest, read
from deep_al.vast_noisy.submission20261019 import adapters as a, propagation, membership, training
HERE=Path(__file__).resolve().parent
PINS={a:'bb11cd4be2f795dce0cba2ce27229d635a8cfdd38965801a2fff6393c0ef1d39',
      propagation:'f41ac619689b1499c6afa6e9556b1e33aba24ca9c8bc6051f9f62cce885405cf',
      training:'ba78150e85fef7a2f6aee8fb1346417328d9af60aad1678a3fd42ca5499a11e0',
      membership:'5350aef66f211b4a713de3365d5c3f7f86876f4677a61c9ee8fcd765df2076e2'}

def config(bank):
    for mod,pin in PINS.items():assert digest(mod.__file__)==pin
    a.reference_identity()
    cfg=a.configuration(epochs=300,seed=0,workers=0,planned_al_rounds=10)
    cfg.defrost()
    classes=50 if bank=='imagenet50' else 100
    cfg.MODEL.NUM_CLASSES=classes
    cfg.CK_ALPHA=cfg.PROPAGATION_SENDER_THRESHOLD=1/classes
    assert cfg.CK_K==13 and cfg.DEGREE_NORMALIZATION_METHOD=='off'
    assert cfg.ACTIVE_LEARNING.BUDGET_SIZE==100 and cfg.ACTIVE_LEARNING.MAX_ITER==10
    assert cfg.TRAIN.BATCH_SIZE==100 and cfg.OPTIM.MAX_EPOCH==300
    return cfg

def write_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj,sort_keys=True)+'\n')
    tmp.replace(path)

def features(bank):
    cfg=config(bank)
    # checked() verifies the full clean label vector and the official CIFAR-100N digest first.
    m,eligible=checked(bank)
    source=Path(m['source'])/'inputs'
    val=np.load(source/('validation.npy' if bank=='imagenet50' else 'partitions/validation_indices.npy'))
    x=arr(m['train'],m['raw_hash'])
    np.testing.assert_array_equal(np.sort(np.r_[eligible,val]),np.arange(len(x)))
    cfg.MODEL.FEATURE_DIM=x.shape[1]
    return cfg,m,x,eligible,val

def build(bank):
    cfg,m,x,eligible,val=features(bank)
    clean=arr(*m['annotations']['clean'])
    for path,pin in m['annotations'].values():
        y=arr(path,pin)
        assert y.shape==clean.shape and y.min()>=0 and y.max()<cfg.MODEL.NUM_CLASSES
    identity=hashlib.sha256(memoryview(np.ascontiguousarray(a.unit_features(x)))).hexdigest()
    graph=read(P/'cifar100_balanced_compare_20261120/study/plan.json')['graph']
    if graph['identity']['normalized_features_sha256']==identity:
        assert graph['identity']['degree']=='off' and graph['identity']['k']==13
        assert digest(graph['path'])==graph['kernel_sha256']
        k=sp.load_npz(graph['path'])
    else:
        k,graph=a.graph(x,cfg,HERE/'graphs'/bank,device='cpu')
    assert graph['identity']['normalized_features_sha256']==identity
    assert k.shape==(len(x),len(x)) and not k.diagonal().any()
    assert (k-k.T).nnz==0
    print(bank,x.shape,eligible.shape,val.shape,k.nnz,graph['kernel_sha256'])
    write_json(HERE/'graphs'/(bank+'.json'),dict(graph=graph,raw=m['raw_hash'],config=cfg.dump(),bank=bank))
if __name__=='__main__':build(BANKS[int(sys.argv[1])])
