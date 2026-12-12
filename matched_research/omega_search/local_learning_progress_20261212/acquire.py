"""Original weighted ProbCover scanner with the specified local progress odds."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from progress import check, pool_weights

ROOT=Path(__file__).resolve().parent
P=ROOT.parent
GEOMETRY=P/"directional_label_weight_20261212"
sys.path.insert(0,str(P/"prototype_maxherding_20261211"))
from maxhead import t,membership,write_csv

ARMS=("progress_pc","permuted_progress_pc")
CASES=("clean","sym20","sym30","sym40","sym50","asym20","asym30","asym40","asym50","cifar100n")


def task(bank,index):
    cases=CASES[:-1] if bank=="imagenet50" else CASES
    return [(a,c) for c in cases for a in ARMS][index]


def acquire(bank,arm,case):
    # Keep the acquisition selector off the classifier's import path.
    sys.path.insert(0,str(P/"graph_variance_weight_20261211"))
    from order import load_source
    from exploratory_nn import neighbors
    from native import worker
    check()
    t.CASES=CASES
    _,src,view,eligible,annotation,observed,truth=t.archive(bank)
    geometry=GEOMETRY/bank;meta=t.read(geometry/"geometry.json")
    assert meta["eligible_sha256"]==t.sha(src/"inputs/eligible.npy")
    for file in ("ball_edges.npy","starts.npz"): assert t.sha(geometry/file)==meta["saved"][file]
    kernel=np.load(meta["kernel"],mmap_mode="r")
    edges=np.load(geometry/"ball_edges.npy",mmap_mode="r")
    stock=load_source("cifar100_probcover_all_20261202/run.py","progress_probcover",
                      "1752cae4a82b87f5d9c80c61f6e059a5bc2f021e9f0ffc88eb57ccbb33e02b17")
    regular,weighted=stock.selectors()
    with np.load(geometry/"starts.npz") as saved: ids=saved["pc"].copy()
    np.testing.assert_array_equal(stock.query(regular,weighted,edges,np.empty(0,int),np.ones(len(eligible))),ids)
    file,digest=annotation[case]
    oracle=worker.AcquiredOracle(file,eligible,digest)
    labels=oracle.query(eligible[ids]);trace=[]
    for b in range(100,1400,100):
        assert len(ids)==b
        w=pool_weights(kernel,ids,labels,arm=="permuted_progress_pc")
        new=np.asarray(stock.query(regular,weighted,edges,ids,w))
        assert len(np.unique(new))==100 and not np.intersect1d(ids,new).size
        trace.append(dict(budget=b,percentiles=np.quantile(w,[.1,.5,.9]).tolist()))
        ids=np.r_[ids,new];labels=np.r_[labels,oracle.query(eligible[new])]
    np.testing.assert_array_equal(labels,observed[case][ids])
    assert len(ids)==len(np.unique(ids))==1400
    order=ROOT/bank/"evaluation/orders"/case;order.mkdir(parents=True,exist_ok=True)
    worker.study.save_npz(order/(arm+".npz"),local=ids,rows=eligible[ids],known=labels)
    (order/(arm+".json")).write_text(json.dumps(trace,indent=2)+"\n")
    train=np.load(view/"train_features.npy",mmap_mode="r");test=np.load(view/"test_features.npy",mmap_mode="r")
    nearest=neighbors(train,test,ids)
    rows=[]
    for k,b in enumerate(range(100,1401,100)):
        assert np.isin(nearest[k],ids[:b]).all()
        rows.append(dict(bank=bank,method=arm,condition=case,budget=b,seed=0,annotation_sha256=digest,
                    membership_key=membership(eligible[ids[:b]],labels[:b]),test_count=len(truth),
                    one_nn=100*np.mean(observed[case][nearest[k]]==truth)))
    dest=ROOT/bank/"counts";dest.mkdir(exist_ok=True)
    write_csv(dest/(case+"_"+arm+".csv"),rows)
    print(bank,case,arm,"all 1400 choices verified",flush=True)


def fit(bank,arm,case):
    spec=importlib.util.spec_from_file_location("graph_original_evaluator",P/"graph_variance_weight_20261211/evaluate.py")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.ROOT=ROOT;module.METHODS=ARMS
    module.fit(bank,arm,case,"screen")


if __name__=="__main__":
    stage,bank,index=sys.argv[1:]
    (acquire if stage=="acquire" else fit)(bank,*task(bank,int(index)))
