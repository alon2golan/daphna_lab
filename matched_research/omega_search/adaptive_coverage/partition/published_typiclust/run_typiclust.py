"""Released cold-start TypiClust, native 45k feature split and all-label evaluation."""
import argparse
import csv
from functools import partial
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import run as study

METHOD = 'typiclust'
SOURCE_SHA = 'f53ee21251e0d58115a340ba8eb57ca7a1e6b93fcdec0ac14fa13f07d777d229'
LOADER_SHA = '4f39a05b230490f0d1720c39ac55bd5793461dd039d4e52cf0b521955a69ac79'
SRC = study.P/'cifar100_published_controls_45k_20261129'
study.ROOT = HERE
study.ACQUIRE = HERE/'acquisitions'
study.heads.HEADS = HERE
study.heads.ACQUIRE = study.ACQUIRE
study.heads.METHODS = (METHOD,)


def from_source(file, sha, name):
    if hashlib.sha256(file.read_bytes()).hexdigest() != sha:
        raise ValueError(f'Released source checksum mismatch: {file}')
    spec=importlib.util.spec_from_file_location(name,file)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def acquire():
    import faiss
    import pandas
    import sklearn
    study.heads.verify_inputs()
    plan=study.worker.checked_plan(HERE)
    arrays,eligible,_=study.worker.load_data(HERE,plan)
    np.testing.assert_array_equal(np.load(SRC/'inputs/global_rows.npy'),eligible)
    tr_path=SRC/'inputs/train_features.npy'
    np.testing.assert_array_equal(np.load(tr_path,mmap_mode='r'),arrays['train.features'][eligible])
    release=from_source(HERE/'typiclust.py',SOURCE_SHA,'published_typiclust')
    loader=from_source(SRC/'sources/features.py',LOADER_SHA,'published_loader')
    loader.DATASET_FEATURES_DICT['train']['CIFAR100']=str(tr_path)
    release.ds_utils=loader
    # scikit-learn 1.0.2, the release version, defaults to 3 mini-batch initializations.
    release.MiniBatchKMeans=partial(release.MiniBatchKMeans,n_init=3)
    backend='faiss_gpu'
    if not hasattr(faiss,'StandardGpuResources') or faiss.get_num_gpus()==0:
        # Released code calls index_cpu_to_all_gpus on an exact FP32 L2 index.
        # Retain that same flat index when the available Faiss build is CPU-only.
        release.faiss.index_cpu_to_all_gpus=lambda flat:flat
        backend='faiss_cpu'
    np.random.seed(0)
    native_train=study.worker.a.unit_features(arrays['train.features'][eligible])
    native_test=study.worker.a.unit_features(arrays['test.features'])
    truth=np.load(study.worker.source.read(HERE/'inputs/provenance.json')['files']['test.labels'])
    nearest={}
    history=np.empty(0,dtype=int)
    unlabeled=np.arange(len(eligible))
    cfg={'DATASET':{'NAME':'CIFAR100'},'RNG_SEED':0}
    for b in plan['budgets']:
        alg=release.TypiClust(cfg,history,unlabeled,100,is_scan=False)
        chosen,remaining=alg.select_samples()
        if len(chosen)!=100 or np.any(np.isin(chosen,history)) or len(np.unique(chosen))!=100:
            raise ValueError('Released selector returned illegal purchases')
        history=np.r_[history,chosen]
        np.testing.assert_array_equal(remaining,np.setdiff1d(unlabeled,chosen))
        unlabeled=remaining
        _,nearest[b]=study.worker.evaluate.one_nn(native_train[history],np.arange(b),native_test,device='cpu')
        print('Verified budget',b,flush=True)
    study.save_histories(METHOD,study.CONDITIONS,plan,eligible,history,nearest,truth)
    study.worker.write(HERE/'release.json',dict(backend=backend,n_init=3,faiss=faiss.__version__,
        sklearn=sklearn.__version__,pandas=pandas.__version__,seed=0,pool_sha256=hashlib.sha256(eligible.astype('<i8').tobytes()).hexdigest(),
        history_sha256=hashlib.sha256(eligible[history].astype('<i8').tobytes()).hexdigest(),source_sha256=SOURCE_SHA))


def collect(only_nn):
    plan=study.worker.checked_plan(HERE)
    eligible=np.load(HERE/'inputs/eligible.npy')
    output=[]
    previous=None
    for c in study.CONDITIONS:
        indices,_,records=study.heads.history(c,METHOD,plan,eligible)
        if previous is None:
            previous=indices
        np.testing.assert_array_equal(previous,indices)
        for r in records:
            if only_nn:
                output.append(r)
                continue
            b=int(r['budget'])
            path=HERE/'trajectories'/f'{c}_{METHOD}'/f'budget_{b:04d}/metrics.json'
            if not path.is_file():
                continue
            m=json.loads(path.read_text())
            if ((m['condition'], m['method'], m['membership_key'], m['annotation_budget'],m['full_test_count'])
                    != (c, METHOD, r['membership_key'],b,10000) or abs(m['accuracy_1nn_percent']-float(r['one_nn']))>.021):
                raise ValueError('Classifier and official acquisition disagree')
            output.append(dict(condition=c,method=METHOD,budget=b,seed=0,mlp=m['classifier_accuracy_percent'],
                            one_nn=m['accuracy_1nn_percent'],membership_key=r['membership_key'],annotation_sha256=r['annotation_sha256']))
    if only_nn and len(output)!=200:
        raise ValueError('Incomplete official 1NN grid')
    if output:
        path=HERE/('one_nn.csv' if only_nn else 'accuracy.csv')
        tmp=path.with_suffix('.tmp')
        with tmp.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(output[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(output)
        tmp.replace(path)
    print('Verified',len(output),'official evaluations',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','acquire','fit','early','collect'])
    p.add_argument('task',type=int,nargs='?')
    a=p.parse_args()
    if a.action=='prepare':
        study.heads.prepare()
    elif a.action=='acquire':
        acquire()
    elif a.action=='fit':
        study.heads.run(study.CONDITIONS[a.task],METHOD)
    else:
        collect(a.action=='early')
