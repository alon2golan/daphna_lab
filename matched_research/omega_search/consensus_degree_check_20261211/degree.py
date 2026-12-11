"""A degree-matched directed graph control for released ProbCover."""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT=Path(__file__).resolve().parent
P=Path("/cs/labs/daphna/tomn/projects")
CAMP=P/"covherding_consensus_probcover_20261211"
BASE=P/"covherding_balanced_coverage_20261211"
CONTROL="pc_raw_matched_target_degree"
SMOOTH="pc_consensus_target"


def module_at(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def representatives(distance,j,q):
    """Return q ascending local candidate indices for target j, self compulsory."""
    n=len(distance)
    if not 1<=q<=n:
        raise ValueError("Target degree outside eligible pool")
    if q==1:return np.array([j],np.int32)
    d=distance.copy()
    d[j]=np.inf
    k=q-1
    cutoff=np.partition(d,k-1)[k-1]
    strict=np.flatnonzero(d<cutoff)
    tied=np.flatnonzero(d==cutoff)[:k-len(strict)]
    return np.sort(np.r_[j,strict,tied]).astype(np.int32)


def fixture():
    # Directed smooth graph: incoming degrees are [1,3,2,2]; outgoing differ.
    smooth=np.array([[1,1,0,0],[0,1,1,1],[0,1,1,0],[0,0,0,1]],bool)
    degree=smooth.sum(axis=0)
    np.testing.assert_array_equal(degree,[1,3,2,2])
    positions=np.array([0.,2.,3.,4.])
    dist=np.abs(positions[:,None]-positions[None,:])
    control=np.zeros_like(smooth)
    for j,q in enumerate(degree):
        control[representatives(dist[:,j],j,q),j]=True
    np.testing.assert_array_equal(control.sum(axis=0),degree)
    assert control.diagonal().all() and not np.array_equal(control,smooth)
    # For target 2 both left and right are distance 1; lower index wins.
    np.testing.assert_array_equal(np.flatnonzero(control[:,2]),[1,2])
    # A duplicated embedding must not evict self when q=1.
    np.testing.assert_array_equal(representatives(np.zeros(4),3,1),[3])
    np.testing.assert_array_equal(representatives(np.zeros(4),3,3),[0,1,3])


def graph_hash(graph):
    h=hashlib.sha256()
    for a in [graph.indptr,graph.indices]:
        h.update(np.ascontiguousarray(a,dtype='<i8').tobytes())
    return h.hexdigest()


def save_csv(path, rows):
    tmp=path.with_suffix(".pending")
    with tmp.open("w") as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader();w.writerows(rows)
    os.replace(tmp,path)


def table(path):
    with path.open() as f:return list(csv.DictReader(f))


def select(bank):
    import torch
    from geometry import sha
    from select_order import selectors
    from select_targets import nearest_other, targets, unit
    fixture()
    out=ROOT/bank
    dest=out/"orders"
    dest.mkdir(exist_ok=True,parents=True)
    src=P/"imagenet50_covsplit_20261208" if bank=="imagenet50" else P/"cifar100_covsplit_20261208"/bank
    base=BASE/bank
    meta=json.loads((base/"geometry.json").read_text())
    audit=json.loads((CAMP/bank/"order_audit.json").read_text())
    geo=Path(json.loads((src/"plan.json").read_text())["geometry"]) if bank=="byol" else src/"geometry"
    common=module_at("backup_study",P/"covherding_two_representative_20261211/study.py")
    raw_path=Path(meta["features_path"])
    eligible_path=src/"inputs/eligible.npy"
    kernel_path=geo/"rbf.npy"
    smooth_order=CAMP/bank/"orders"/(SMOOTH+".npz")
    for f,h in [(raw_path,meta["feature_sha256"]), (eligible_path,meta["eligible_sha256"]),
                (kernel_path,common.KERNEL_SHA[bank]),(base/"graph.npz",meta["graph_sha256"]),
                (smooth_order,audit["order_sha256"])]:
        assert sha(f)==h, f
    assert audit["features_sha256"]==meta["feature_sha256"] and audit["eligible_sha256"]==meta["eligible_sha256"]
    delta=.65 if bank=="imagenet50" else .50
    assert meta["radius"]==audit["radius"]==delta
    eligible=np.load(eligible_path)
    x=unit(np.ascontiguousarray(np.load(raw_path,mmap_mode="r")[eligible]))
    t=targets(x,nearest_other(np.load(kernel_path,mmap_mode="r")))
    z=torch.from_numpy(x);smooth_z=torch.from_numpy(t)
    n=len(x)
    blocks=[];nself=0
    for lo in range(0,n,128):
        within=(torch.cdist(z[lo:lo+128],smooth_z)<delta).numpy()
        i=np.arange(len(within))
        nself+=int((~within[i,lo+i]).sum())
        within[i,lo+i]=True
        blocks.append(sparse.csr_matrix(within))
    sm=sparse.vstack(blocks,format="csr")
    if (nself,sm.nnz)!=(audit["added_self_edges"],audit["consensus_edges"]) or not sm.diagonal().all():
        raise ValueError(f"Strict-radius replay differs: self additions {nself}, edges {sm.nnz}; "
                         f"expected {audit['added_self_edges']}, {audit['consensus_edges']}")
    q=sm.getnnz(axis=0)
    indptr=np.r_[0,np.cumsum(q,dtype=np.int64)]
    indices=np.empty(indptr[-1],dtype=np.int32)
    for lo in range(0,n,128):
        # Distances from raw target j to every raw candidate; not the outgoing degree.
        d=torch.cdist(z[lo:lo+128],z).numpy()
        for step,row in enumerate(d):
            j=lo+step
            indices[indptr[j]:indptr[j+1]]=representatives(row,j,int(q[j]))
    raw=sparse.csc_matrix((np.ones(len(indices),bool),indices,indptr),shape=(n,n)).tocsr()
    np.testing.assert_array_equal(raw.getnnz(axis=0),q)
    assert raw.nnz==sm.nnz and raw.diagonal().all()
    pc,official,_=selectors()
    def acquire(graph):
        coo=graph.tocoo()
        edges=np.stack([coo.row,coo.col]); history=np.empty(0,dtype=int)
        ones=np.ones(n)
        for b in range(100,1401,100):
            history=np.r_[history,pc.query(official,None,edges,history,ones)]
            assert len(history)==len(np.unique(history))==b
        return history
    original=sparse.load_npz(base/"graph.npz")
    assert original.nnz==audit["original_edges"]
    for g,ref in ((original,base/"orders/pc_calibrated.npz"),(sm,smooth_order)):
        with np.load(ref) as f:
            picks=acquire(g)
            np.testing.assert_array_equal(picks,f["local"])
            np.testing.assert_array_equal(eligible[picks],f["rows"])
        print("Replayed",ref.name,1400,flush=True)
    picks=acquire(raw)
    target=dest/(CONTROL+".npz")
    pc.save_npz(target,local=picks,rows=eligible[picks])
    np.save(out/"target_degree.npy",q)
    inside=raw.multiply(sm).nnz
    result=dict(bank=bank,radius=delta,eligible_sha256=sha(eligible_path),feature_sha256=sha(raw_path),
        calibrated_graph_sha256=sha(base/"graph.npz"),smoothed_graph_structure_sha256=graph_hash(sm),
        matched_raw_graph_structure_sha256=graph_hash(raw),matched_target_degree_sha256=sha(out/"target_degree.npy"),
        degrees_identical=True,targets=n,smoothed_edges=sm.nnz,matched_raw_edges=raw.nnz,
        original_raw_edges=original.nnz,common_edges=inside,changed_edges_per_arm=raw.nnz-inside,
        identical_target_neighborhoods=int(np.count_nonzero((raw!=sm).getnnz(axis=0)==0)),
        degree_quantiles=np.quantile(q,[0,.25,.5,.75,.95,.99,1]).tolist(),smoothed_added_self=nself,
        replayed_calibrated_order_sha256=sha(base/"orders/pc_calibrated.npz"),replayed_smooth_order_sha256=sha(smooth_order),
        new_order_sha256=sha(target),verified_replay_budget=1400)
    (out/"audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result,flush=True)


def nearest(bank):
    orig=module_at("consensus_pc",CAMP/"pilot.py")
    orig.METHOD=CONTROL
    orig.ROOT=ROOT
    orig.nearest(bank)
    folder=ROOT/bank
    key=lambda r: (r["condition"],int(r["budget"]),r["annotation_sha256"],int(r["seed"]),int(r["test_count"]))
    prev=table(CAMP/bank/"nearest.csv")
    current=table(folder/"nearest.csv")
    seen={key(r):int(r["correct"]) for r in prev if r["method"]=="pc_calibrated"}
    assert seen=={key(r):int(r["correct"]) for r in current if r["method"]=="pc_calibrated"}
    candidate={key(r):r for r in prev if r["method"]==SMOOTH}
    ctrl={key(r):r for r in current if r["method"]==CONTROL}
    assert set(ctrl)==set(candidate)==set(seen)
    paired=[]
    for k in sorted(ctrl):
        c,b,h,s,n=k
        a,z=candidate[k],ctrl[k]
        paired.append(dict(bank=bank,condition=c,budget=b,seed=s,annotation_sha256=h,test_count=n,
                     smooth=float(a["one_nn"]),degree_control=float(z["one_nn"]),gain=100*(int(a["correct"])-int(z["correct"]))/n))
    save_csv(folder/"paired_nearest.csv",paired)
    summary=[]
    for c in sorted({r["condition"] for r in paired}):
        differences=[r["gain"] for r in paired if r["condition"]==c]
        assert len(differences)==14
        wins=sum(x>0 for x in differences)
        mean=float(np.mean(differences))
        summary.append(dict(bank=bank,condition=c,budgets=14,wins=wins,mean_gain=mean,positive=mean>0 and wins>=8))
    passing={s["condition"] for s in summary if s["positive"]}
    trigger=bank!="imagenet50" and (bool({"clean","cifar100n"}&passing) or len({f"sym{r}" for r in (20,30,40,50)}&passing)>=3)
    for s in summary:s["trigger_native"]=trigger
    save_csv(folder/"nearest_summary.csv",summary)
    print(summary,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("bank",choices=["byol","simclr","imagenet50"])
    p.add_argument("stage",choices=["select","nearest","prepare","fit","export"])
    p.add_argument("i",type=int,nargs="?")
    a=p.parse_args()
    if a.stage=="select":select(a.bank)
    elif a.stage=="nearest":nearest(a.bank)
    else:
        common=module_at("native_backup",P/"covherding_two_representative_20261211/study.py")
        common.METHOD,common.ROOT=CONTROL,ROOT
        common.evaluate(a.bank,a.stage,a.i)
        if a.stage=="export":
            original=table(CAMP/a.bank/"accuracy.csv")
            raw=table(ROOT/a.bank/"accuracy.csv")
            index=lambda r:(r["condition"],int(r["budget"]),r["seed"],r["annotation_sha256"],r["test_count"])
            matched={index(r):r for r in original if r["method"]==SMOOTH}
            control={index(r):r for r in raw if r["method"]==CONTROL}
            assert len(raw)==len(control)==24 and set(matched)==set(control)
            result=[]
            for key,z in sorted(control.items()):
                c,b,seed,h,n=key
                s=matched[key]
                result.append(dict(bank=a.bank,condition=c,budget=b,seed=seed,annotation_sha256=h,test_count=n,
                    smooth_mlp=float(s["mlp"]),degree_control_mlp=float(z["mlp"]),
                    mlp_gain=float(s["mlp"])-float(z["mlp"]),smooth_one_nn=float(s["one_nn"]),
                    degree_control_one_nn=float(z["one_nn"]),one_nn_gain=float(s["one_nn"])-float(z["one_nn"])))
            save_csv(ROOT/a.bank/"paired_native.csv",result)
