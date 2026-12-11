"""Matched 5K posterior target weight experiments, fixed cold start and greedy marginal."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
from scipy import sparse

ROOT=Path(__file__).resolve().parent
PARENT=ROOT.parent
CACHE=Path("/tmp/gv-posterior-20261211")
CIF=Path("/tmp/gv-local-simclr-20261211")
STL=Path("/tmp/graph-weight-stl10")
sys.path.insert(0,str(PARENT));import selector as g
sys.path.insert(0,str(PARENT.parent/"adaptive_coverage/partition"));from partition import spherical_kmeans
ARMS=("posterior_local","posterior_cluster","posterior_count")
BUDGETS=range(100,1401,100)


def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def inputs(bank):
    if bank=="local_simclr":
        meta=json.loads((PARENT/bank/"manifest.json").read_text())
        sys.path.insert(0,str(PARENT.parents[1]/"human_grid"))
        from prepare_labels import prepare
        prepare(CIF/"human.pt",CIF/"train_targets.npy",CACHE/"human-verified")
        rows=np.load(CIF/"eligible_rows.npy")
        assert sha(CIF/"eligible_rows.npy")==meta["files"]["eligible_rows"]
        files=[CIF/(m+".npy") for m in ("eligible","test","test_targets")]
        assert all(sha(f)==meta["files"][f.stem] for f in files)
        obs={}
        for name,digest in meta["labels"].items():
            c,draw=name.split("_");f=CIF/("observed_"+name+".npy");assert sha(f)==digest
            obs[(c,int(draw))]=(np.load(f)[rows],digest)
        cap=100; orig=CIF/"orders/maxherding.npy"
    else:
        meta=json.loads((PARENT/bank/"bank_audit.json").read_text())
        pin=json.loads((PARENT.parent/"prototype_stl10_20261211/manifest.json").read_text())["files"]
        files=[STL/"inputs"/(v+".npy") for v in ("train_features","test_features","test_targets")]
        assert all(sha(f)==meta["feature_hashes"][f.stem] for f in files[:2])
        assert sha(files[2])==pin["test_targets"]
        obs={}
        for c,draw in [("clean",-1),*[(f"sym{r}",s) for r in (20,30,40,50) for s in (21,22)]]:
            name="train_targets" if c=="clean" else c+f"_draw{draw}";f=STL/"inputs"/(name+".npy")
            assert sha(f)==pin[name];obs[(c,draw)]=(np.load(f),pin[name])
        cap=10;rows=np.arange(5000);orig=STL/"orders/maxherding.npy"
    return *(np.load(f,mmap_mode="r") for f in files),obs,rows,cap,np.load(orig)


def nearest_graph(z,m):
    n=len(z);indices=np.empty((n,m),np.int32)
    for lo in range(0,n,128):
        sim=z[lo:lo+128]@z.T
        for off,row in enumerate(sim):
            j=lo+off;row[j]=-np.inf
            cut=np.partition(row,n-(m-1))[n-(m-1)]
            near=np.flatnonzero(row>cut)
            ties=np.flatnonzero(row==cut)[:m-1-len(near)]
            indices[j]=np.sort(np.r_[j,near,ties])
    return sparse.csr_matrix((np.ones(n*m,np.int32),indices.ravel(),np.arange(0,n*m+1,m)),shape=(n,n))


def weight(method,H,k,chosen,labels,C):
    if method=="posterior_unit":return np.ones(len(k))
    if method=="posterior_cluster":
        counts=np.zeros((C,C),np.int32);np.add.at(counts,(k[chosen],labels),1)
        cnt=counts[k]
    else:
        A=H[:,chosen]
        if method=="posterior_count":return 1/(np.asarray(A.sum(1)).ravel()+2)
        one=np.eye(C,dtype=np.int32)[labels]
        cnt=A@one
    n=cnt.sum(axis=1)
    p=(cnt+1/C)/(n[:,None]+1)
    return (1-(p*p).sum(axis=1))/(n+2)


def run(bank):
    root=CACHE/bank;root.mkdir(parents=True,exist_ok=True)
    x,_,_,obs,_,C,physical=inputs(bank)
    z=x/np.linalg.norm(x,axis=1,keepdims=True)
    ker=(np.load(CIF/"kernel.npy",mmap_mode="r") if bank=="local_simclr" else np.exp(-np.maximum(2-2*z@z.T,0)))
    N=len(x);m=(N+C-1)//C
    H=nearest_graph(z,m);k,_,it=spherical_kmeans(z,C,0);nc=np.bincount(k)
    assert (H.diagonal()==1).all() and (np.diff(H.indptr)==m).all()
    first=physical[:100];floor=ker[first].max(axis=0).astype(float);edges=g.positive_edges(ker,floor)
    for method in ("posterior_unit","posterior_count","posterior_local","posterior_cluster"):
        for (c,s),(y,_) in obs.items():
            if method in ("posterior_unit","posterior_count") and c!="clean":continue
            out=root/(method+("_"+c+"_"+str(s) if method in ("posterior_local","posterior_cluster") else "")+".npy")
            if out.exists():continue
            covered=floor.copy();hist=first.copy()
            for b in BUDGETS[1:]:
                w=weight(method,H,k,hist,y[hist],C)
                q=g.gaussian_batch(edges,covered,hist,w,100)
                hist=np.r_[hist,q];assert len(set(hist))==b
            tmp=out.with_suffix(".pending.npy");np.save(tmp,hist);tmp.replace(out)
            print(bank,method,c,s,flush=True)
    unit=np.load(root/"posterior_unit.npy")
    if bank=="local_simclr":np.testing.assert_array_equal(unit,physical)
    audit=dict(bank=bank,N=N,C=C,m=m,clusters=nc.tolist(),cluster_iterations=it,matching_ordered=int((unit==physical).sum()),overlap=len(np.intersect1d(unit,physical)),shared_first100=bool(np.array_equal(unit[:100],first)),
               orders={p.stem:sha(p) for p in root.glob("*.npy")})
    (ROOT/bank/"audit.json").write_text(json.dumps(audit,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("bank");run(p.parse_args().bank)
