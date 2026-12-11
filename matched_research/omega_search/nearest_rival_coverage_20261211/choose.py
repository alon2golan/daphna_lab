"""Exact cold-start greedy Gaussian coverage above each target's nearest rival."""
import argparse
import hashlib
import heapq
import json
import os
from pathlib import Path

import numpy as np
from scipy import sparse

P=Path("/cs/labs/daphna/tomn/projects")
ROOT=Path(__file__).resolve().parent
BAL=P/"covherding_balanced_coverage_20261211"
METHOD="nearest_rival_coverage"
BANKS=("byol","simclr","imagenet50")
RAW={"byol":"31f8c13336b52bd31cca6c21abf9dc4ecc39d13283243d4dc6581a8206fffb4f",
     "simclr":"aeb9b37305ee7f156c8b873f46237b7830b7fc21d2a99a539915645547692bea",
     "imagenet50":"db88b0df5597073d953f1d72a7375c11a4d3b63aa8bb613854d340f650593516"}


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def nearest_rival(kernel,groups,block=64):
    floor=np.zeros(len(groups),dtype=kernel.dtype)
    for lo in range(0,len(groups),block):
        rivals=groups[lo:lo+block,None]!=groups[None,:]
        np.maximum(floor,np.max(kernel[lo:lo+block],axis=0,where=rivals,initial=0),out=floor)
    return floor


def above_floor(kernel,floor,block=64):
    chunks=[]
    for lo in range(0,len(floor),block):
        margin=kernel[lo:lo+block].astype(np.float64)-floor
        np.maximum(margin,0,out=margin)
        chunks.append(sparse.csr_matrix(margin))
    return sparse.vstack(chunks,format="csr")


def choose(affinity,budget):
    best=np.zeros(affinity.shape[1],dtype=np.float64)
    bounds=np.asarray(affinity.sum(axis=1,dtype=np.float64)).ravel()
    heap=[(-float(score),i,0) for i,score in enumerate(bounds)]
    heapq.heapify(heap)
    picks=[]
    for step in range(budget):
        while True:
            _,i,stamp=heapq.heappop(heap)
            a,b=affinity.indptr[i:i+2]
            ids=affinity.indices[a:b]
            values=affinity.data[a:b]
            if stamp==step:
                break
            gain=float(np.maximum(values-best[ids],0).sum(dtype=np.float64))
            heapq.heappush(heap,(-gain,i,step))
        picks.append(i)
        best[ids]=np.maximum(best[ids],values)
    return np.asarray(picks)


def direct(kernel,floor,budget):
    chosen=[];current=floor.astype(np.float64).copy()
    for _ in range(budget):
        gain=np.maximum(kernel-current,0).sum(axis=1,dtype=np.float64)
        gain[chosen]=-np.inf
        i=int(np.argmax(gain))
        chosen.append(i)
        current=np.maximum(current,kernel[i])
    return np.asarray(chosen)


def self_test():
    rng=np.random.default_rng(7)
    for k in (rng.random((21,21)).astype(np.float32),rng.integers(0,5,(21,21)).astype(np.float32),np.ones((21,21),np.float32)):
        groups=np.arange(len(k))%4
        tau=nearest_rival(k,groups,4)
        expected=np.array([max(k[i,j] for i in range(len(k)) if groups[i]!=groups[j]) for j in range(len(k))])
        np.testing.assert_array_equal(expected,tau)
        for floor in (tau,np.zeros_like(tau)):
            graph=above_floor(k,floor,4)
            np.testing.assert_array_equal(choose(graph,20),direct(k,floor,20))
            if floor is tau:
                row,col=graph.nonzero()
                np.testing.assert_array_equal(groups[row],groups[col])


def run(bank):
    from dense_backup import greedy
    self_test()
    root=ROOT/bank
    cal=BAL/bank
    src=P/"imagenet50_covsplit_20261208" if bank=="imagenet50" else P/"cifar100_covsplit_20261208"/bank
    meta=json.loads((cal/"geometry.json").read_text())
    if bank=="byol":
        geom=Path(json.loads((src/"plan.json").read_text())["geometry"])
        first=np.load(P/"cifar100_broadcast_margin_20261129/sparse/cache/first.npy")
    else:
        geom=src/"geometry"
        with np.load(src/"orders"/("clean" if bank=="imagenet50" else "geometry")/"maxherding.npz") as f:
            first=f["local"][:100]
    matrix_file=geom/"rbf.npy"
    for path,digest in ((matrix_file,RAW[bank]),(cal/"clusters.npy",meta["clusters_sha256"]),
                        (src/"inputs/eligible.npy",meta["eligible_sha256"]),(meta["features_path"],meta["feature_sha256"])):
        if sha(path)!=digest: raise ValueError(f"Changed archived geometric input {path}")
    k=np.load(matrix_file,mmap_mode="r")
    eligible=np.load(src/"inputs/eligible.npy")
    g=np.load(cal/"clusters.npy")
    if k.shape!=(len(eligible),len(eligible)) or g.shape!=eligible.shape or len(np.unique(g))!=(50 if bank=="imagenet50" else 100):
        raise ValueError("Wrong eligible bank, frozen k-means or Gaussian matrix")
    np.testing.assert_array_equal(greedy(k,[],100,0),first)
    print(bank,"zero-threshold MaxHerding first 100 reproduced",flush=True)
    floor=nearest_rival(k,g)
    edges=above_floor(k,floor)
    coo=edges.tocoo(copy=False)
    np.testing.assert_array_equal(g[coo.row],g[coo.col])
    picks=choose(edges,1400)
    if len(np.unique(picks))!=1400: raise ValueError("Repeated new selection")
    direct_first=np.asarray(edges.sum(axis=1)).ravel().argmax()
    if direct_first!=picks[0]: raise ValueError("First proposed pick differs from exact score")
    file=root/"orders"/f"{METHOD}.npz"
    file.parent.mkdir(exist_ok=True,parents=True)
    tmp=file.with_suffix(".tmp.npz")
    np.savez(tmp,local=picks,rows=eligible[picks])
    os.replace(tmp,file)
    (root/"order_audit.json").write_text(json.dumps(dict(bank=bank,eligible_sha256=meta["eligible_sha256"],
        clusters_sha256=meta["clusters_sha256"],feature_sha256=meta["feature_sha256"],kernel_sha256=RAW[bank],order_sha256=sha(file),
        n=len(k),edges=int(edges.nnz),floor_min=float(floor.min()),floor_median=float(np.median(floor)),
        floor_max=float(floor.max()),mixed_positive_edges=0,max_first100_replay=100,
        overlap_max_first100=int(np.isin(picks[:100],first).sum())),indent=2)+"\n")
    print(bank,"verified order",len(picks),"edges",edges.nnz,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bank",choices=(*BANKS,"test"))
    b=cli.parse_args().bank
    self_test() if b=="test" else run(b)
