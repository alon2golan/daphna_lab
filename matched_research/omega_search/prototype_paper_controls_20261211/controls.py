"""Complete the published-control menu against frozen prototype-transfer conditions."""
import argparse
import csv
from functools import partial
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import torch
import grid
from native import worker
from snapshot_io import use_copied_inputs
import transfer
import released_typiclust as typi

ROOT=Path(__file__).resolve().parent
P=ROOT.parent
BAL=P/"covherding_balanced_coverage_20261211"
IMAGE=P/"imagenet50_covsplit_20261208"
BUDGETS=list(range(100,1401,100))
PRIORITY=[100,400,800,1400]
FIELDS="bank method condition budget seed annotation_sha256 mlp membership_key provenance".split()


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m


def archive(bank):
    _, src, view, elig, ann, obs, truth=transfer.archive(bank)
    return src,view,elig,ann,obs,truth


def path(bank,c,m):
    return ROOT/bank/"orders"/c/(m+".npz")


def save(p,**arrays):
    p.parent.mkdir(parents=True,exist_ok=True)
    worker.study.save_npz(p,**arrays)


def typiclust():
    _,view,elig,_,_,_=archive("simclr")
    release=typi.load(typi.RELEASE,"typi_selector",typi.SOURCE_SHA)
    loader=typi.load(typi.LOADER,"typi_loader",typi.LOADER_SHA)
    loader.DATASET_FEATURES_DICT["train"]["CIFAR100"]=str(view/"train_features.npy")
    release.ds_utils=loader;release.MiniBatchKMeans=partial(release.MiniBatchKMeans,n_init=3)
    release.faiss.index_cpu_to_all_gpus=lambda i:i
    np.random.seed(0)
    ordered=np.empty(0,int); remaining=np.arange(len(elig))
    for b in BUDGETS:
        sel=release.TypiClust({"DATASET":{"NAME":"CIFAR100"},"RNG_SEED":0},ordered,remaining,100,is_scan=False)
        q,rest=sel.select_samples()
        assert len(np.unique(q))==100 and np.isin(q,remaining).all()
        np.testing.assert_array_equal(rest,np.setdiff1d(remaining,q))
        ordered=np.r_[ordered,q];remaining=rest
    save(ROOT/"simclr/typiclust.npz",local=ordered,rows=elig[ordered],source_sha256=typi.SOURCE_SHA)


def released(bank,c):
    src,view,elig,ann,obs,_=archive(bank)
    p=path(bank,c,"released_uherding")
    if bank=="imagenet50" and c=="clean":
        with np.load(P/"released_u_imagenet_20261211/order.npz") as h:
            np.testing.assert_array_equal(elig[h["local"]],h["rows"])
            np.testing.assert_array_equal(obs[c][h["local"]],h["known"])
            save(p,**{k:h[k] for k in h.files})
        return
    wrapper=P/"cifar100_published_uherding_byol_20261203/run.py"
    assert transfer.sha(wrapper)=="11f6de6a2dedafee88fbfac0bac25e1cf399063d1971b59f2d4a3bb9e5337275"
    txt=wrapper.read_text()
    if bank=="imagenet50":txt=txt.replace('"CIFAR100"','"IMAGENET50"')
    ns=dict(__name__="pinned_u_binding",__file__=str(wrapper))
    exec(compile(txt,str(wrapper),"exec"),ns)
    ns["verified_source"]()
    if bank=="imagenet50":cfg=grid.config()
    else:
        use_copied_inputs(worker.evaluate.inputs)
        _,e,cfg=worker.load_data(src,worker.checked_plan(src));np.testing.assert_array_equal(e,elig)
    raw=np.load(view/"train_features.npy")
    z=worker.a.unit_features(raw); dataset=torch.utils.data.TensorDataset(torch.from_numpy(z),torch.zeros(len(z),dtype=torch.long))
    cls,count=ns["released_selector"](raw); rng=np.random.RandomState(0); proof=np.random.RandomState(0)
    oracle=worker.AcquiredOracle(ann[c][0],elig,ann[c][1])
    selected=np.array([],int); y=np.array([],int);left=np.arange(len(elig))
    for b in BUDGETS:
        directory=ROOT/bank/"rounds"/c/f"{b:04d}"
        directory.mkdir(exist_ok=True,parents=True); dest=directory/"history.npz"
        expected=proof.permutation(left)[:count(len(selected),100,35000)]
        if dest.exists():
            with np.load(dest) as h:
                np.testing.assert_array_equal(h["previous"],selected)
                q,can,old=h["q"],h["can"],h["y"]
                np.testing.assert_array_equal(rng.permutation(left)[:len(can)],can)
            ys=oracle.query(elig[q]);np.testing.assert_array_equal(ys,old)
        else:
            q,can,band,temp=ns["choose"](cls,count,rng,raw,z,dataset,cfg,selected,y,left,directory)
            ys=oracle.query(elig[q]);save(dest,previous=selected,q=q,can=can,y=ys,bandwidth=band,temperature=temp)
        np.testing.assert_array_equal(expected,can)
        assert len(np.unique(q))==100 and np.isin(q,can).all() and not np.isin(q,selected).any()
        selected=np.r_[selected,q];y=np.r_[y,ys];left=np.setdiff1d(left,q)
        torch.cuda.empty_cache()
    save(p,local=selected,rows=elig[selected],known=y)


def order(bank,c,m,elig,obs):
    dest=path(bank,c,m)
    if m in {"released_uherding","uherding"}:source=dest
    elif m=="pc_calibrated":source=BAL/bank/"orders/pc_calibrated.npz"
    else:source=(P/"covherding_consensus_target_20261211/imagenet50/orders/released_typiclust.npz" if bank=="imagenet50" else ROOT/"simclr/typiclust.npz")
    with np.load(source) as h:
        local,rows=h["local"][:1400],h["rows"][:1400]
        assert len(np.unique(rows))==1400
        np.testing.assert_array_equal(elig[local],rows)
        y=obs[c][local]
        if "known" in h:np.testing.assert_array_equal(y,h["known"][:1400])
    if dest!=source:save(dest,local=local,rows=rows,known=y)
    return rows,y


def fit(bank,c,m, fresh_image_inputs=None, fresh_draw=None):
    src,view,elig,ann,obs,truth=archive(bank)
    rows,y=order(bank,c,m,elig,obs)
    root=ROOT/bank
    scores=root/"output"/f"{c}_{m}.csv";scores.parent.mkdir(exist_ok=True,parents=True)
    result=[]
    seeds=list(csv.DictReader((ROOT/"reuse.csv").open()))
    reused={ (r["condition"],r["membership_key"]):r for r in seeds if r["bank"]==bank}
    if bank!="imagenet50":
        use_copied_inputs(worker.evaluate.inputs); plan=worker.checked_plan(src)
        arrays,e,cfg=worker.load_data(src,plan);np.testing.assert_array_equal(e,elig)
        input_root=root/"inputs"
        if not input_root.exists():
            try:input_root.symlink_to((src/"inputs").resolve(),target_is_directory=True)
            except FileExistsError:pass
        assert input_root.resolve()==(src/"inputs").resolve()
        noise=plan["noises"][c]
        if fresh_draw is None:assert noise["observed_sha256"]==ann[c][1]
        else:
            noise=dict(noise,observed_path=str(ann[c][0]),observed_sha256=ann[c][1])
            plan=dict(plan,noises={**plan["noises"],c:noise})
        task=dict(id=f"{c}_{m}",method=m,condition=c,noise_type=noise["type"],noise_rate=noise["requested_rate"])
    else:
        assert transfer.sha(Path(grid.__file__))=="9f9aadcc4bad3338be8570129f73fcd0f6488072c34f87fd5106ac47040d3be8"
        t=Path(grid.__file__).read_text().replace("assert len(rows) == 2000 or","assert len(rows) == 1400 or")
        ns=dict(grid.__dict__);exec(compile(t,grid.__file__,"exec"),ns);ns.update(ROOT=root,task=lambda _: (c,m))
        if fresh_image_inputs is not None:ns["INPUT"]=fresh_image_inputs
    existing={int(r["budget"]):r for r in csv.DictReader(scores.open())} if scores.exists() else {}
    for b in PRIORITY+[x for x in BUDGETS if x not in PRIORITY]:
        key=worker.study.membership_key(rows[:b],y[:b])
        reuse=existing.get(b) or reused.get((c,key))
        if reuse:
            assert reuse["annotation_sha256"]==ann[c][1] and int(reuse["seed"])==0 and int(reuse["budget"])==b and reuse["membership_key"]==key
            mlp=float(reuse["mlp"]); provenance=reuse["provenance"]
        elif bank=="imagenet50":
            ns["BUDGETS"]=(b,);ns["fit"](0)
            r=next(csv.DictReader((root/"trajectories"/f"{c}_{m}"/"accuracy.csv").open()))
            assert r["membership_key"]==key;mlp=float(r["mlp"]);provenance="native ImageNet50 300-epoch MLP"
        else:
            with worker.lock(root/"fit_locks"/(key+".lock")):
                score=worker.evaluate.checkpoint(root,root/"trajectories"/f"{c}_{m}"/f"budget_{b:04d}",plan,task,arrays,rows[:b],y[:b],elig[~np.isin(elig,rows[:b])],{})
            assert score["membership_key"]==key and score["full_test_count"]==len(truth)
            mlp=score["classifier_accuracy_percent"];provenance="native CIFAR100 300-epoch MLP"
        result.append(dict(bank=bank,method=m,condition=c,budget=b,seed=0,annotation_sha256=ann[c][1],mlp=mlp,membership_key=key,provenance=provenance))
        tmp=scores.with_suffix(".pending")
        with tmp.open("w") as f:
            w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows(sorted(result,key=lambda r:r["budget"]))
        tmp.replace(scores)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode");p.add_argument("bank");p.add_argument("condition",nargs="?");p.add_argument("method",nargs="?")
    a=p.parse_args()
    if a.mode=="acquire":released(a.bank,a.condition)
    elif a.mode=="typi":typiclust()
    elif a.mode=="fit":fit(a.bank,a.condition,a.method)
