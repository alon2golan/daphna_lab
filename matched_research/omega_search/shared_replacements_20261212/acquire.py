import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from scipy import sparse
from weight import check,score
from ball_vote import probcover_weighted

ROOT=Path(__file__).resolve().parent
LIB=ROOT.parent
sys.path.insert(0,str(LIB/"relative_density_weight_20261212"))
from orders import DATA, FULL, STL, STL_DATA, sha, unit
sys.path.insert(0,str(LIB/"graph_variance_weight_20261211"))
from selector import gaussian_batch,positive_edges


def load(path,name):
    sys.path.insert(0,str(path.parent))
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def run(bank,parent):
    check()
    assert bank in ("cifar","stl") and parent in ("probcover","maxherding")
    out=ROOT/bank;out.mkdir(exist_ok=True)
    flip=load(LIB/"augmentation_stability_20261212/acquire.py","coimprove_stock_probcover")
    query,original,_=flip.stock_query()
    weighted,pc_status=probcover_weighted(Path("/private/tmp/gv-local-simclr-20261211/prob_cover.py"))
    directory=Path("/private/tmp/flip-agreement-20261212")/bank
    balls=sparse.load_npz(directory/"edges.npz")
    pairs=np.stack(balls.nonzero())
    near=np.load(directory/"near.npy")
    assert near.shape==(balls.shape[0],13) and not np.any(near==np.arange(len(near))[:,None])
    ref_dir=DATA if bank=="cifar" else STL_DATA
    parent_file=ref_dir/"orders"/(parent+".npy")
    checkfile=LIB/"relative_density_weight_20261212"/bank/"geometry.json"
    receipt=json.loads(checkfile.read_text())[parent]
    assert receipt["unit_replay"]==1400 and sha(parent_file)==receipt["reference_sha256"]
    reference=np.load(parent_file)
    kernel=np.load(DATA/"kernel.npy" if bank=="cifar" else directory/"kernel.npy",mmap_mode="r")
    if parent=="maxherding" and bank=="stl":
        import torch
        torch.set_num_threads(2)
        stl=load(STL/"run.py","coimprove_stock_stl")
        raw=STL_DATA/"inputs/train_features.npy"
        assert sha(raw)==json.loads((STL/"bank_audit.json").read_text())["feature_hashes"]["train_features"]
        z=torch.from_numpy(np.ascontiguousarray(unit(np.load(raw))))
        rbf,_,modified=stl.published_max()
        source_kernel=rbf.compute_kernel(z,z,1.,batch_size=1024).contiguous()
        kernel=source_kernel.numpy()
    warm=reference[:100]
    initial=np.max(kernel[warm],axis=0) if parent=="maxherding" else (balls[warm].getnnz(axis=0)>0).astype(float)
    edges=positive_edges(kernel,initial) if parent=="maxherding" else balls
    def choose(ids,coverage,w):
        if parent=="probcover":
            return np.asarray(query(original,weighted,pairs,ids,w))
        if bank=="stl":
            return np.asarray(stl.max_batch(modified,rbf,z,source_kernel,ids,w))
        return np.asarray(gaussian_batch(edges,coverage.copy(),ids.tolist(),w,100))
    for arm in ("unit","shared","independent"):
        dest=out/(parent+"_"+arm+".npy")
        ids=warm.copy();coverage=initial.copy();trace=[]
        for b in range(100,1400,100):
            w=np.ones(len(kernel)) if arm=="unit" else score(edges,coverage,ids,near,arm=="independent")
            previous_fallbacks=pc_status["fallback"]
            new=choose(ids,coverage,w)
            assert len(np.unique(new))==100 and not np.intersect1d(ids,new).size
            if arm=="unit":
                np.testing.assert_array_equal(new,reference[b:b+100])
            trace.append(dict(budget=b,minimum=float(w.min()),mean=float(w.mean()),maximum=float(w.max()),
                              zero_gain_fallbacks=pc_status["fallback"]-previous_fallbacks,
                              overlap_with_parent=int(np.intersect1d(new,reference[b:b+100]).size)))
            ids=np.r_[ids,new]
            if parent=="probcover":
                coverage[balls[new].indices]=1
            else:
                for pos in range(0,len(new),20):
                    np.maximum(coverage,kernel[new[pos:pos+20]].max(0),out=coverage)
        np.save(dest,ids)
        (out/(parent+"_"+arm+".json")).write_text(json.dumps(dict(
            parent_order_sha256=sha(parent_file),order_sha256=sha(dest),prior_unit_selections=1400,
            neighbor_file_sha256=sha(directory/"near.npy"),steps=trace),indent=2)+"\n")
        print(bank,parent,arm,len(ids),flush=True)


if __name__=="__main__":
    run(*sys.argv[1:])
