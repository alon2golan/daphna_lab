import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from scipy import sparse
from directions import alignment,verify

ROOT=Path(__file__).resolve().parent
P=ROOT.parent
GEOMETRY=P/'graph_variance_weight_20261211'
sys.path.insert(0,str(P/'prototype_maxherding_20261211'))
from maxhead import membership,t,write_csv
sys.path.insert(0,str(P/'provisional_agreement_20261212'))
# Load acquisition code only during selection. Its selector.py shadows the
# archive classifier's different selector module if imported before fit().

ARMS=('directional_pc','directional_max','shuffled_pc','shuffled_max')
CASES=('clean','sym20','sym30','sym40','sym50','asym20','asym30','asym40','asym50','cifar100n')
BUDGETS=tuple(range(100,1401,100))
t.CASES=CASES


def pc_functions():
    from acquire import load_source
    pc=load_source('cifar100_probcover_all_20261202/run.py','matched_probcover',
                   '1752cae4a82b87f5d9c80c61f6e059a5bc2f021e9f0ffc88eb57ccbb33e02b17')
    released,weighted=pc.selectors()
    return pc,released,weighted


def prepare(bank):
    from acquire import raw_inputs,update_owners,gaussian_batch,positive_edges
    verify()
    kernel,balls,eligible,maxref,pcref,meta=raw_inputs(bank)
    prior=t.read(P/'provisional_agreement_20261212'/bank/'order_audit.json')
    assert prior['kernel_sha256']==meta['kernel_sha256'] and prior['eligible_sha256']==meta['eligible_sha256']
    for arm in ('agreement_max','agreement_pc'):
        assert prior['arms'][arm]['unit_replay']==1400
    out=ROOT/bank;out.mkdir(exist_ok=True)
    first=maxref[:100];cover=np.zeros(len(kernel),dtype=kernel.dtype)
    np.testing.assert_array_equal(gaussian_batch(kernel,cover.copy(),[],np.ones(len(kernel)),100),first)
    pc,original,weighted=pc_functions();pairs=np.stack(balls.nonzero())
    np.testing.assert_array_equal(pc.query(original,weighted,pairs,np.empty(0,int),np.ones(len(kernel))),pcref[:100])
    update_owners(kernel,first,cover,np.full(len(kernel),-1,dtype=int))
    sparse.save_npz(out/'positive_edges.npz',positive_edges(kernel,cover),compressed=False)
    np.save(out/'ball_edges.npy',pairs)
    np.savez(out/'starts.npz',max=first,pc=pcref[:100])
    manifest=t.read(GEOMETRY/bank/'evaluation_manifest.json')
    assert manifest['eligible_sha256']==meta['eligible_sha256'] and len(eligible)==len(kernel)
    shutil.copyfile(GEOMETRY/bank/'evaluation_manifest.json',out/'evaluation_manifest.json')
    paths=('positive_edges.npz','ball_edges.npy','starts.npz')
    meta.update(kernel=str(kernel.filename),saved={name:t.sha(out/name) for name in paths})
    (out/'geometry.json').write_text(json.dumps(meta,indent=2)+'\n')


def task(bank,index):
    cases=CASES[:-1] if bank=='imagenet50' else CASES
    return [(m,c) for c in cases for m in ARMS][index]


def acquire(bank,arm,case):
    from acquire import update_owners,gaussian_batch
    from exploratory_nn import neighbors
    from native import worker
    out=ROOT/bank;meta=t.read(out/'geometry.json')
    _,src,view,eligible,annotations,observed,truth=t.archive(bank)
    assert meta['eligible_sha256']==t.sha(src/'inputs/eligible.npy')
    path,pin=annotations[case];oracle=worker.AcquiredOracle(path,eligible,pin)
    kernel=np.load(meta['kernel'],mmap_mode='r');family=arm.rsplit('_',1)[1]
    edges_file=out/('ball_edges.npy' if family=='pc' else 'positive_edges.npz')
    for f in [edges_file,out/'starts.npz']:assert t.sha(f)==meta['saved'][f.name]
    if family=='pc':
        edges=np.load(edges_file,mmap_mode='r');pc,original,weighted=pc_functions()
    else:
        edges=sparse.load_npz(edges_file)
    with np.load(out/'starts.npz') as h:ids=h[family].copy()
    known=oracle.query(eligible[ids]);classes=meta['classes']
    assert classes==(50 if bank=='imagenet50' else 100)
    coverage=np.zeros(len(kernel),dtype=kernel.dtype);owner=np.full(len(kernel),-1,dtype=np.int32)
    update_owners(kernel,ids,coverage,owner)
    trace=[]
    for budget in BUDGETS[:-1]:
        assert len(ids)==budget
        w=alignment(kernel,ids,known,owner,classes,shuffle=arm.startswith('shuffled'))
        if len(np.unique(known))<2 or w[~np.isin(np.arange(len(w)),ids)].max()<1e-12:w.fill(1.)
        if family=='pc':extra=np.asarray(pc.query(original,weighted,edges,ids,w),dtype=int)
        else:extra=np.asarray(gaussian_batch(edges,coverage.copy(),ids.tolist(),w,100),dtype=int)
        assert len(extra)==100 and not np.intersect1d(extra,ids).size
        trace.append(dict(budget=budget,p10=float(np.quantile(w,.1)),median=float(np.median(w)),p90=float(np.quantile(w,.9))))
        ids=np.r_[ids,extra];known=np.r_[known,oracle.query(eligible[extra])]
        update_owners(kernel,extra,coverage,owner)
    assert len(ids)==len(np.unique(ids))==1400
    np.testing.assert_array_equal(known,observed[case][ids])
    d=out/'evaluation/orders'/case;d.mkdir(parents=True,exist_ok=True)
    worker.study.save_npz(d/(arm+'.npz'),local=ids,rows=eligible[ids],known=known)
    (d/(arm+'.json')).write_text(json.dumps(trace,indent=2)+'\n')
    train=np.load(view/'train_features.npy',mmap_mode='r');test=np.load(view/'test_features.npy',mmap_mode='r')
    nearest=neighbors(train,test,ids);rows=[]
    for i,b in enumerate(BUDGETS):
        assert set(np.unique(nearest[i])).issubset(set(ids[:b]))
        rows.append(dict(bank=bank,method=arm,condition=case,budget=b,seed=0,annotation_sha256=pin,
            membership_key=membership(eligible[ids[:b]],known[:b]),one_nn=100*np.mean(observed[case][nearest[i]]==truth),test_count=len(truth)))
    store=out/'counts';store.mkdir(exist_ok=True)
    write_csv(store/(case+'_'+arm+'.csv'),rows)
    print(bank,case,arm,'all 14 verified',flush=True)


def fit(bank,arm,case):
    spec=importlib.util.spec_from_file_location('original_readout',GEOMETRY/'evaluate.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.ROOT=ROOT;module.METHODS=ARMS
    module.fit(bank,arm,case,'screen')


if __name__=='__main__':
    stage,bank=sys.argv[1:3]
    if stage=='prepare':prepare(bank)
    elif stage=='acquire':acquire(bank,*task(bank,int(sys.argv[3])))
    elif stage=='fit':fit(bank,*task(bank,int(sys.argv[3])))
    else:raise ValueError(stage)
