"""Complete four-reference transfer gate and six-reference contextual controls on raw cosine 1NN."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import exploratory_nn as original

P=Path("/cs/labs/daphna/tomn/projects")
ROOT=Path(__file__).resolve().parent
SRC=P/"cifar100_covsplit_20261208/byol"
BAL=P/"covherding_balanced_coverage_20261211/byol"
HUMAN=P/"cifar100n_expansion_20261129/inputs"
ARM="consensus_target"
PRIMARY=("maxherding","uherding","probcover","pc_calibrated")
EXTRA=("typiclust","released_uherding_byol")
CASES=("clean","sym20","sym30","sym40","sym50","cifar100n")
BUDGETS=tuple(range(100,1401,100))


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def membership(rows,labels):
    h=hashlib.sha256()
    for v in (rows,labels):
        arr=np.ascontiguousarray(v,dtype=np.int64)
        h.update(str(arr.shape).encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def save(name,rows):
    path=ROOT/(name+".csv")
    tmp=path.with_suffix(".pending")
    with tmp.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader();w.writerows(rows)
    tmp.replace(path)


def get_order(method,case,eligible):
    if method==ARM:
        path=ROOT/"byol/orders/consensus_target.npz"
    elif method=="pc_calibrated":
        path=BAL/"orders/pc_calibrated.npz"
    elif method=="probcover":
        path=P/"cifar100_probcover_all_20261202/runs/clean/probcover/history.npz"
    elif method=="typiclust":
        path=P/"cifar100_partition_weights_20261203/published_typiclust/acquisitions/runs/clean/typiclust/history.npz"
    elif method=="released_uherding_byol":
        base=P/"cifar100_published_uherding_byol_20261203/trajectories"/f"{case}_{method}"
        prefix=[]
        for b in BUDGETS:
            with np.load(base/f"query_{b:04d}/history.npz") as q:
                np.testing.assert_array_equal(q["previous"],prefix)
                prefix.extend(q["picked"].tolist())
        return eligible[np.asarray(prefix)]
    else:
        directory=P/"cifar100_herding_20261119/study"
        if case=="cifar100n": directory=P/"cifar100n_expansion_20261129/herding/reference"
        if case=="sym40": directory=P/"cifar100_grid_fill_20261201"
        if method=="maxherding": case,directory="clean",P/"cifar100_herding_20261119/study"
        path=directory/"trajectories"/f"{case}_{method}"/"inputs_1400/partitions/labeled_indices.npy"
        return np.load(path)
    with np.load(path) as h:
        local=h["local"] if "local" in h else h["local_indices"]
        rows=h["rows"] if "rows" in h else h["global_rows"]
        np.testing.assert_array_equal(eligible[local[:1400]],rows[:1400])
        return rows[:1400]


def bootstrap(sample, hits, truth):
    order=np.argsort(truth,kind="stable")
    _,counts=np.unique(truth,return_counts=True)
    names=[ARM,*PRIMARY,*EXTRA]
    flags=np.stack([hits[m][:,order] for m in names])
    flat=np.ascontiguousarray(flags.reshape(-1,len(truth)).T,dtype=np.float32)
    rng=np.random.default_rng(0)
    curves=[]
    for start in range(0,2000,50):
        weights=np.concatenate([rng.multinomial(n,np.full(n,1/n),size=50) for n in counts],axis=1)
        curves.append((weights.astype(np.float32)@flat).reshape(50,len(names),14)*(100/len(truth)))
    values=np.concatenate(curves)
    records=[]
    for ref in (*PRIMARY,*EXTRA,"best_four","best_six"):
        if ref.startswith("best"):
            refs=PRIMARY if ref=="best_four" else (*PRIMARY,*EXTRA)
            control=values[:,[names.index(m) for m in refs]].max(axis=1)
        else:
            control=values[:,names.index(ref)]
        diff=values[:,0]-control
        lo,hi=np.quantile(diff.mean(axis=1),[.025,.975])
        records.append(dict(sample=sample,condition="clean",reference=ref,low_pp=float(lo),high_pp=float(hi),draws=2000,seed=0))
    return records


def run():
    if digest(original.__file__)!="94ebfe7b9e78424f58de68b3c52c03ebe6de2b2f401d80c4ea76050e0f3f322b":
        raise ValueError("Changed cosine readout")
    prov=read(SRC/"inputs/provenance.json")
    for k in ("train.features","train.labels","test.features","test.labels"):
        if digest(prov["files"][k])!=prov["sha256"][k]:
            raise ValueError(f"Wrong feature bank or label vector {k}")
    x,y,xt,yt=(np.load(prov["files"][k],mmap_mode="r") for k in ("train.features","train.labels","test.features","test.labels"))
    np.testing.assert_array_equal(y,np.load(HUMAN/"clean.npy"))
    source=read(SRC/"plan.json")
    hashes={c:source["noises"][c]["observed_sha256"] for c in CASES}
    if hashes["cifar100n"]!=digest(HUMAN/"human.npy") or hashes["cifar100n"]!="fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319":
        raise ValueError("Unverified official human vector")
    eligible=np.load(SRC/"inputs/eligible.npy")
    val_path=SRC/"inputs/partitions/validation_indices.npy"
    if digest(val_path)!=source["input_sha256"]["partitions/validation_indices.npy"]:
        raise ValueError("Changed held-out validation indices")
    val=np.load(val_path)
    np.testing.assert_array_equal(y[val],np.load(SRC/"inputs/validation_labels.npy"))
    if np.intersect1d(eligible,val).size or len(val)!=5000 or len(eligible)!=45000 or len(yt)!=10000:
        raise ValueError("Changed train, validation or test split")
    with (ROOT/"reference_checks.csv").open() as f:
        control={(r["condition"],r["method"],int(r["budget"])):r for r in csv.DictReader(f)}
    frozen={}
    counts=[];pairs=[];summary=[];intervals=[]
    for sample,test,truth,cases in [("test",xt,yt,CASES),("validation",x[val],y[val],("clean",))]:
        for case in cases:
            info=source["noises"][case]
            if digest(info["observed_path"])!=hashes[case]: raise ValueError("Changed annotation vector")
            labels=np.load(info["observed_path"])
            hits={}
            for method in (ARM,*PRIMARY,*EXTRA):
                order=get_order(method,case,eligible)
                if order.shape!=(1400,) or len(np.unique(order))!=1400 or not np.isin(order,eligible).all():
                    raise ValueError(f"Ineligible or repeated purchase in {method}")
                key=(sample,method,hashlib.sha256(order.astype("<i8").tobytes()).hexdigest())
                if key not in frozen: frozen[key]=original.neighbors(x,test,order)
                hits[method]=(labels[frozen[key]]==truth)
                for ix,b in enumerate(BUDGETS):
                    acc=100*hits[method][ix].mean()
                    mem=membership(order[:b],labels[order[:b]])
                    row=control.get((case,method,b))
                    archive_accuracy=None
                    if method!=ARM and method!="pc_calibrated" and row is None:raise ValueError(f"Missing published control {case}/{method}/{b}")
                    if row is not None and sample=="test":
                        archive_accuracy=float(row["one_nn"])
                        if (row["membership_key"]!=mem or row["annotation_sha256"]!=hashes[case] or abs(acc-archive_accuracy)>.02000001):
                            raise ValueError(f"Reference diverges {case}/{method}/{b}: {acc}, {archive_accuracy}, {mem} vs {row['membership_key']}")
                    counts.append(dict(sample=sample,condition=case,method=method,budget=b,seed=0,
                                       annotation_sha256=hashes[case],membership_key=mem,correct=int(hits[method][ix].sum()),
                                       total=len(truth),one_nn=acc,archived_one_nn=archive_accuracy))
            for ref in (*PRIMARY,*EXTRA,"best_four","best_six"):
                m=PRIMARY if ref=="best_four" else (*PRIMARY,*EXTRA) if ref=="best_six" else (ref,)
                acc=np.stack([hits[n].mean(axis=1)*100 for n in m])
                best=np.argmax(acc,axis=0)
                score=hits[ARM].mean(axis=1)*100
                delta=(score-acc[best,np.arange(14)]).round(6)
                for ix,b in enumerate(BUDGETS):
                    pairs.append(dict(sample=sample,condition=case,reference=ref,selected_reference=m[best[ix]],budget=b,
                                      one_nn=score[ix],reference_one_nn=acc[best[ix],ix],delta_pp=delta[ix]))
                summary.append(dict(sample=sample,condition=case,reference=ref,mean_pp=delta.mean(),wins=int((delta>0).sum()),
                                    ties=int((delta==0).sum()),budgets=14,passes=bool(delta.mean()>=.5-1e-9 and (delta>0).sum()>=12)))
            if case=="clean": intervals.extend(bootstrap(sample,hits,truth))
    save("accuracy",counts);save("paired",pairs);save("summary",summary);save("intervals",intervals)
    print("Completed",len(counts),"absolute scores",len(pairs),"paired cells",flush=True)


if __name__=="__main__":
    run()
