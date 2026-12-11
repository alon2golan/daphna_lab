"""Prospective transfer of frozen consensus-target geometry to Tiny ImageNet BYOL."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil

import numpy as np
from scipy import sparse
import torch
from geometry import sha
from select_targets import unit, nearest_other, targets, self_test
from gaussian_order import choose
from split_selector import Continuation, prepare as prepare_sparse
from native import worker

ROOT=Path(__file__).resolve().parent
BANK=Path("/cs/labs/daphna/itai.david/representations_bank/tinyimagenet_byol_resnet18")
P=ROOT.parent
PREFIX="byol_tiny_imagenet_resnet18_"
PINS={"train_embeddings.npy":"82a6df69f26dc1a0b22bf31fcabe614f5079f12096377e2cc374e7ffd602c8ed",
      "train_labels.npy":"fd297be84d7737ab295f758c1e5829a00e5015a983c7f2de51e2baafa6dc6e79",
      "val_embeddings.npy":"58b56242bac4ca78df47c27654d6fe8744684d764b76f0f7e10dc1d5382a7718",
      "val_labels.npy":"1b845c070e6b2b36084a7ecbcc161b329047b2857928218f345261eaac224977",
      "train_metadata.json":"27def86a214e867500e0ce10ad6e38ad5e66bbbbf62029f61b66ec3a5f88af08",
      "val_metadata.json":"123e781f43a68675cf0cb49a1eb99fc1ccdbedf01cec4079e551262b16a8f7f8"}
C=("clean","sym20","sym30","sym40","sym50")
B=tuple(range(100,1401,100))
FIXED=("maxherding","probcover","pc_calibrated","consensus_target","released_typiclust")


def bank(name):
    return np.load(BANK/(PREFIX+name+".npy"),mmap_mode="r")


def split():
    for name,expected in PINS.items():
        assert sha(BANK/(PREFIX+name))==expected
    for name,n in (("train",100000),("val",10000)):
        m=json.loads((BANK/(PREFIX+name+"_metadata.json")).read_text())
        assert (m["dataset"],m["model"],m["split"],m["num_samples"],m["embedding_dim"])==("tiny_imagenet","byol_resnet18",name,n,512)
        assert bank(name+"_embeddings").shape==(n,512)
    perm=np.random.default_rng(0).permutation(100000)
    hold=np.sort(perm[:10000]);eligible=np.sort(perm[10000:])
    assert not np.intersect1d(hold,eligible).size
    np.save(ROOT/"eligible.npy",eligible); np.save(ROOT/"holdout.npy",hold)
    np.save(ROOT/"eligible_features.npy",bank("train_embeddings")[eligible])
    y=bank("train_labels")
    np.testing.assert_array_equal(np.bincount(y),np.full(200,500))
    np.testing.assert_array_equal(np.bincount(bank("val_labels")),np.full(200,50))
    worker.write(ROOT/"manifest.json",dict(bank=str(BANK),pins=PINS,seed=0,eligible_sha256=sha(ROOT/"eligible.npy"),
       holdout_sha256=sha(ROOT/"holdout.npy"),features_sha256=sha(ROOT/"eligible_features.npy")))
    write_noise()


def write_noise():
    manifest=json.loads((ROOT/"manifest.json").read_text())
    assert sha(ROOT/"eligible.npy")==manifest["eligible_sha256"] and sha(ROOT/"holdout.npy")==manifest["holdout_sha256"]
    eligible=np.load(ROOT/"eligible.npy"); hold=np.load(ROOT/"holdout.npy")
    y=bank("train_labels")
    rng=np.random.default_rng(np.random.SeedSequence([0,1]))
    draws=[rng.permutation(rows) for rows in (eligible,hold)]
    wrong=(y+rng.integers(1,200,len(y)))%200
    for c in C:
        obs=y.copy()
        if c!="clean":
            rate=int(c[-2:])
            for draw in draws:
                ix=draw[:len(draw)*rate//100]
                obs[ix]=wrong[ix]
                assert np.count_nonzero(obs[draw]!=y[draw])==len(ix)
            assert np.count_nonzero(obs!=y)==len(y)*rate//100
        np.save(ROOT/(c+".npy"),obs)
    manifest.update(noise_stream=[0,1],
        eligible_noise_counts={c:int(np.count_nonzero(np.load(ROOT/(c+".npy"))[eligible]!=y[eligible])) for c in C},
        annotations={c:sha(ROOT/(c+".npy")) for c in C})
    worker.write(ROOT/"manifest.json",manifest)


def eligible_features():
    m=json.loads((ROOT/"manifest.json").read_text())
    assert sha(ROOT/"eligible_features.npy")==m["features_sha256"]
    return np.load(ROOT/"eligible_features.npy",mmap_mode="r")


def save_order(m,local,known=None):
    elig=np.load(ROOT/"eligible.npy")
    assert local.shape==(1400,) and len(np.unique(local))==1400 and 0<=local.min()<=local.max()<len(elig)
    d=ROOT/"orders";d.mkdir(exist_ok=True)
    worker.study.save_npz(d/(m+".npz"),local=local,rows=elig[local],**({"known":known} if known is not None else {}))


def local_kernel(x,t):
    # Slurm reserves 52 GiB of node-local RAM. An anonymous 30.2 GiB
    # float32 matrix avoids filesystem quota/sparse mmap SIGBUS on /tmp.
    n=len(x)
    mat=np.empty((n,n),dtype=np.float32)
    torch.backends.cuda.matmul.allow_tf32=False
    a,b=torch.from_numpy(x).cuda(),torch.from_numpy(t).cuda()
    for lo in range(0,n,128):
        mat[lo:lo+128]=torch.cdist(a[lo:lo+128],b).square_().neg_().exp_().cpu().numpy()
    np.testing.assert_allclose(mat[3,:32],np.exp(-np.sum((x[3]-t[:32])**2,axis=1)),rtol=1e-5,atol=3e-6)
    return mat


def geometry(kind):
    self_test()
    x=unit(np.asarray(eligible_features()))
    if kind=="raw":
        mat=local_kernel(x,x)
        picks=choose(mat,1400)
        save_order("maxherding",picks)
        near=nearest_other(mat,13)
        for i in np.linspace(0,len(x)-1,48,dtype=int):
            expected=np.argsort(-mat[i],kind="stable")
            np.testing.assert_array_equal(expected[expected!=i][:13],near[i])
        np.save(ROOT/"nearest13.npy",near)
        prepare_sparse(mat,picks[:100],ROOT/"cache")
        cont=Continuation(ROOT/"cache")
        second,_=cont.query(np.ones(len(x)))
        np.testing.assert_array_equal(second,picks[100:200])
    else:
        near=np.load(ROOT/"nearest13.npy")
        mat=local_kernel(x,targets(x,near))
        save_order("consensus_target",choose(mat,1400))


def pc():
    from sklearn.cluster import KMeans
    from select_order import selectors
    x=unit(np.asarray(eligible_features()))
    labels=KMeans(n_clusters=200,n_init=1,random_state=0,algorithm="lloyd",max_iter=300,tol=1.e-4).fit_predict(x)
    assert len(np.unique(labels))==200
    np.save(ROOT/"kmeans.npy",labels)
    torch.backends.cuda.matmul.allow_tf32=False
    z=torch.from_numpy(x).cuda(); l=torch.as_tensor(labels,device=z.device)
    dmin=np.empty(len(x),dtype="float32")
    for lo in range(0,len(x),128):
        d=torch.cdist(z[lo:lo+128],z)
        d.masked_fill_(l[lo:lo+128,None]==l[None,:],float("inf"))
        dmin[lo:lo+len(d)]=d.min(dim=1).values.cpu().numpy()
    curve=[(i/20,float(np.mean(dmin>=np.float32(i/20)))) for i in range(21)]
    radius=max(r for r,p in curve if p>=.95)
    assert radius>0
    original,selector,_=selectors()
    orders={}
    for m,r in (("probcover",.65),("pc_calibrated",radius)):
        if r not in orders:
            blocks=[]
            for lo in range(0,len(x),128):
                blocks.append(sparse.csr_matrix((torch.cdist(z[lo:lo+128],z)<r).cpu().numpy()))
            graph=sparse.vstack(blocks,format="csr")
            assert graph.diagonal().all()
            coo=graph.tocoo()
            edge=np.stack((coo.row,coo.col))
            history=np.empty(0,dtype=int)
            for budget in B:
                batch=original.query(selector,None,edge,history,np.ones(len(x),dtype=int))
                history=np.r_[history,batch]
            orders[r]=history
        save_order(m,orders[r])
    worker.write(ROOT/"radius.json",dict(radius=radius,purity_curve=curve,k=200))


def typiclust():
    import faiss
    import released_typiclust as ref
    from functools import partial
    code=ref.load(ref.RELEASE,"pinned_typiclust",ref.SOURCE_SHA)
    loader=ref.load(ref.LOADER,"pinned_loader",ref.LOADER_SHA)
    eligible_features()
    loader.DATASET_FEATURES_DICT["train"]["TINYIMAGENET"]=str(ROOT/"eligible_features.npy")
    code.ds_utils=loader;code.MiniBatchKMeans=partial(code.MiniBatchKMeans,n_init=3)
    code.faiss.index_cpu_to_all_gpus=lambda index:index
    np.random.seed(0)
    cfg={"DATASET":{"NAME":"TINYIMAGENET"},"RNG_SEED":0}
    local=np.empty(0,dtype=int); remaining=np.arange(90000)
    for b in B:
        sel=code.TypiClust(cfg,local,remaining,100,is_scan=False)
        batch,rest=sel.select_samples()
        np.testing.assert_array_equal(rest,np.setdiff1d(remaining,batch))
        local=np.r_[local,batch];remaining=rest
        print("TypiClust",b,flush=True)
    save_order("released_typiclust",local)


def uherding(c):
    raw=np.asarray(eligible_features());z=worker.a.unit_features(raw)
    cfg=worker.a.configuration(epochs=300,seed=0,workers=0);cfg.defrost()
    cfg.MODEL.NUM_CLASSES=200;cfg.MODEL.FEATURE_DIM=512
    eligible=np.load(ROOT/"eligible.npy")
    m=json.loads((ROOT/"manifest.json").read_text())
    oracle=worker.AcquiredOracle(ROOT/(c+".npy"),eligible,m["annotations"][c])
    cont=Continuation(ROOT/"cache")
    h=np.load(ROOT/"cache/first.npy"); known=oracle.query(eligible[h])
    with np.load(ROOT/"orders/maxherding.npz") as ref: np.testing.assert_array_equal(ref["local"][:100],h)
    for b in B[1:]:
        v,_=worker.evaluate.calibrated_margin(raw,z,h,known,cfg,ROOT/"calibration"/c/f"{len(h):04d}")
        new,_=cont.query(v)
        known=np.r_[known,oracle.query(eligible[new])];h=np.r_[h,new]
    np.testing.assert_array_equal(known,np.load(ROOT/(c+".npy"))[eligible[h]])
    save_order("uherding_"+c,h,known)


def score(mode):
    from exploratory_nn import neighbors
    ids=np.load(ROOT/"eligible.npy"); hold=np.load(ROOT/"holdout.npy")
    x=bank("train_embeddings"); train_y=bank("train_labels")
    orders={}
    names=FIXED if mode=="geometry" else FIXED+tuple("uherding_"+c for c in C)
    for m in names:
        with np.load(ROOT/"orders"/(m+".npz")) as h:
            rows=h["rows"]; np.testing.assert_array_equal(ids[h["local"]],rows)
            assert not np.intersect1d(rows,hold).size
            if m.startswith("uherding_"): np.testing.assert_array_equal(h["known"],np.load(ROOT/(m.removeprefix("uherding_")+".npy"))[rows])
        orders[m]=rows
    out=[];summary=[]
    for sample,z,truth in (("official_validation",bank("val_embeddings"),bank("val_labels")),("heldout_train",x[hold],train_y[hold])):
        if mode=="geometry" and sample=="heldout_train":continue
        nearest={m:neighbors(x,z,h) for m,h in orders.items()}
        for c in C:
            y=np.load(ROOT/(c+".npy"))
            refs=["maxherding","probcover","pc_calibrated"]
            if mode=="full":refs.append("uherding_"+c)
            acc={m:(y[nearest[m]]==truth).mean(axis=1)*100 for m in ("consensus_target","released_typiclust",*refs)}
            for label,grp in [(m,[m]) for m in (*refs,"released_typiclust")]+[("best_"+mode,refs),("best_"+mode+"_plus_typiclust",[*refs,"released_typiclust"])]:
                best=np.maximum.reduce([acc[m] for m in grp]);delta=acc["consensus_target"]-best
                wins=int((delta>1e-8).sum());mean=float(delta.mean())
                summary.append(dict(sample=sample,condition=c,reference=label,wins=wins,ties=int((abs(delta)<1e-8).sum()),
                                    budgets=14,mean_gain_pp=mean,primary_pass=(wins>=12 and mean>=.5-1.e-8) if c=="clean" and mode=="full" and label=="best_full" and sample=="official_validation" else ""))
                for i,b in enumerate(B):
                    out.append(dict(sample=sample,condition=c,budget=b,reference=label,strongest=max(grp,key=lambda m:acc[m][i]),
                                    consensus=acc["consensus_target"][i],control=best[i],gain_pp=delta[i]))
    for name,lines in (("summary",summary),("paired",out)):
        with (ROOT/f"{mode}_{name}.csv").open("w") as f:
            w=csv.DictWriter(f,fieldnames=list(lines[0]));w.writeheader();w.writerows(lines)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=("split","noise","raw","consensus","pc","typiclust","uherding","score"))
    cli.add_argument("arg",nargs="?")
    a=cli.parse_args()
    if a.action=="noise":write_noise()
    elif a.action in ("raw","consensus"):geometry(a.action)
    elif a.action=="uherding":uherding(C[int(a.arg)])
    elif a.action=="score":score(a.arg)
    else: globals()[a.action]()
