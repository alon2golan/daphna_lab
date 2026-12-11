"""Fixed STL10 comparisons with distinct eligible and official assessment roles."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
P=ROOT.parent
DATA=ROOT/"inputs"
CASES=["clean",*[f"sym{r}_draw{s}" for s in (21,22) for r in (20,30,40,50)]]
B=tuple(range(100,1401,100));FIRST=(100,400,800,1400)
METHODS=("maxherding","probcover","pc_calibrated","typiclust","uherding","released_uherding")
sys.path.insert(0,str(P/"prototype_transfer_20261211"))
import transfer as t


def data(name):
    f=DATA/(name+".npy")
    assert t.sha(f)==t.read(DATA/"manifest.json")["files"][name]
    return np.load(f,mmap_mode="r")


def save(name,order,y=None):
    folder=ROOT/"orders"
    folder.mkdir(exist_ok=True)
    assert len(np.unique(order))==len(order) and (np.asarray(order)>=0).all() and max(order)<5000
    np.savez(folder/(name+".npz"),rows=order,**({"known":y[order]} if y is not None else {}))


def raw():
    from gaussian_order import choose
    from split_selector import Continuation,prepare
    z=torch.from_numpy(t.original(False)["unit"](data("train_features")).astype(np.float32))
    mat=torch.cdist(z,z).square_().neg_().exp_().numpy()
    h=choose(mat,1400)
    prepare(mat,h[:100],ROOT/"cache")
    cont=Continuation(ROOT/"cache")
    for i in range(100,1400,100):
        advanced,_=cont.query(np.ones(len(z)))
        np.testing.assert_array_equal(advanced,h[i:i+100])
    save("maxherding",h)


def pc():
    from sklearn.cluster import KMeans
    from select_order import selectors
    z=t.original(False)["unit"](data("train_features")).astype(np.float32)
    y=KMeans(n_clusters=10,n_init=1,random_state=0,algorithm="lloyd",max_iter=300,tol=1e-4).fit_predict(z)
    d=torch.cdist(torch.from_numpy(z),torch.from_numpy(z)).numpy()
    against=np.where(y[:,None]==y[None,:],np.inf,d).min(axis=1)
    curve=[(i/20,float(np.mean(against>=np.float32(i/20)))) for i in range(21)]
    radius=max(r for r,v in curve if v>=.95)
    assert radius>0
    out=dict(radius=radius,purity=curve,pin="7be124e6335b3a3be5ac59a5fe5086c32f9a5437cf2f1772815439f29ceb6e92",terminated={})
    helper,published,_=selectors()
    for m,r in (("probcover",.65),("pc_calibrated",radius)):
        edges=np.vstack(np.nonzero(d<r))
        hist=np.empty(0,int)
        for b in B:
            try:found=helper.query(published,None,edges,hist,np.ones(len(y)))
            except (ValueError,AssertionError) as exc:
                covered=np.isin(edges[0],hist)
                left=np.setdiff1d(np.arange(len(y)),edges[1,covered])
                if len(left)>=100:raise
                out["terminated"][m]=dict(last_legal=len(hist),uncovered=len(left),reason=str(exc))
                break
            hist=np.r_[hist,found]
        save(m,hist)
    (ROOT/"calibration.json").write_text(json.dumps(out,indent=2))


def typi():
    import released_typiclust as ref
    from functools import partial
    code=ref.load(ref.RELEASE,"official_typiclust",ref.SOURCE_SHA)
    loader=ref.load(ref.LOADER,"official_loader",ref.LOADER_SHA)
    data("train_features")
    loader.DATASET_FEATURES_DICT["train"]["STL10"]=str(DATA/"train_features.npy")
    code.ds_utils=loader
    code.MiniBatchKMeans=partial(code.MiniBatchKMeans,n_init=3)
    code.faiss.index_cpu_to_all_gpus=lambda idx:idx
    np.random.seed(0)
    order=np.empty(0,int);rest=np.arange(5000)
    for b in B:
        sel=code.TypiClust({"DATASET":{"NAME":"STL10"},"RNG_SEED":0},order,rest,100,is_scan=False)
        query,left=sel.select_samples()
        np.testing.assert_array_equal(left,np.setdiff1d(rest,query))
        order=np.r_[order,query];rest=left
    save("typiclust",order)


def config():
    from native import worker
    cfg=worker.a.configuration(epochs=300,seed=0,workers=0);cfg.defrost()
    cfg.MODEL.NUM_CLASSES=10;cfg.MODEL.FEATURE_DIM=512
    return cfg


def obs(c):return data("train_targets" if c=="clean" else c)


def uh(c,released):
    from native import worker
    from split_selector import Continuation
    x=data("train_features")
    z=worker.a.unit_features(x)
    cfg=config();y=obs(c)
    if released:
        wrapper=P/"cifar100_published_uherding_byol_20261203/run.py"
        assert t.sha(wrapper)=="11f6de6a2dedafee88fbfac0bac25e1cf399063d1971b59f2d4a3bb9e5337275"
        ns=dict(__name__="released_binding",__file__=str(wrapper))
        exec(compile(wrapper.read_text().replace('"CIFAR100"','"STL10"').replace('feature_type!="byol"','feature_type!="simclr"').replace('FEATURE="byol"','FEATURE="simclr"'),str(wrapper),"exec"),ns)
        cls,count=ns["released_selector"](x)
        dataset=torch.utils.data.TensorDataset(torch.from_numpy(z),torch.zeros(len(x),dtype=torch.long))
        rng=np.random.RandomState(0);order=np.empty(0,int)
        for b in B:
            folder=ROOT/"probes"/"adaptive"/c/str(b);folder.mkdir(exist_ok=True,parents=True)
            picked,_,_,_=ns["choose"](cls,count,rng,x,z,dataset,cfg,order,y[order],np.setdiff1d(np.arange(len(x)),order),folder)
            order=np.r_[order,picked]
        name="released_uherding"
    else:
        cont=Continuation(ROOT/"cache")
        order=np.load(ROOT/"cache/first.npy")
        for b in B[1:]:
            margin,_=worker.evaluate.calibrated_margin(x,z,order,y[order],cfg,ROOT/"probes"/"full"/c/str(b))
            picks,_=cont.query(margin);order=np.r_[order,picks]
        name="uherding"
    save(name+"_"+c,order,y)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["raw","pc","typi","uherding","released_uherding"])
    p.add_argument("index",nargs="?",type=int)
    a=p.parse_args()
    if a.action.endswith("uherding"):uh(CASES[a.index],a.action=="released_uherding")
    else:globals()[a.action]()
