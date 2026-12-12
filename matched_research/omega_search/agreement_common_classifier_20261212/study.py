"""Score the same two frozen heads on the exact acquired labels of all eight policies."""
import csv
import hashlib
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
P = ROOT.parent
MAX = P/"prototype_maxherding_20261211"
sys.path[:0] = [str(P/"prototype_common_head_20261211"), str(MAX), str(MAX/"confirmation")]
from maxhead import PROTO, membership, read_order, t, write_csv
from fresh import fixed_orders
import importlib.util

spec=importlib.util.spec_from_file_location("original_common_head",P/"prototype_common_head_20261211/study.py")
common=importlib.util.module_from_spec(spec)
spec.loader.exec_module(common)

CASES=("clean","sym20","sym30","sym40","sym50","asym20","asym30","asym40","asym50","cifar100n")
DRAWS=(2026121201, 2026121202)


def checked_order(path, eligible, annotation=None):
    with np.load(path, allow_pickle=False) as f:
        ids = f["local"]
        np.testing.assert_array_equal(eligible[ids],f["rows"])
        if annotation is not None:
            np.testing.assert_array_equal(annotation[ids],f["known"])
    assert len(ids)==len(np.unique(ids))==1400
    return ids


def byol_asym40_order(eligible, labels, digest):
    # This trajectory was added in the Dec 1 grid completion alongside sym40.
    folder=P/"cifar100_grid_fill_20261201/trajectories/asym40_uherding"
    rows=np.load(folder/"inputs_1400/partitions/labeled_indices.npy", allow_pickle=False)
    assert len(rows)==len(np.unique(rows))==1400 and rows.min()>=0 and rows.max()<50000
    inverse=np.full(50000,-1,int)
    inverse[eligible]=np.arange(len(eligible))
    ids=inverse[rows]
    assert ids.min()>=0
    np.testing.assert_array_equal(eligible[ids],rows)
    with (P/"graph_variance_weight_20261211/archive_native.csv").open() as f:
        archived=[r for r in csv.DictReader(f) if r["bank"]=="byol" and r["method"]=="uherding"
                  and r["condition"]=="asym40" and r["seed"]=="0"]
    assert sorted(int(r["budget"]) for r in archived)==list(range(100,1401,100))
    for row in archived:
        b=int(row["budget"])
        assert row["annotation_sha256"]==digest
        assert row["membership_key"]==membership(rows[:b],labels[ids[:b]])
    return ids


def run(bank, task):
    t.CASES=CASES
    all_cases=CASES[:-1] if bank=="imagenet50" else CASES
    tasks=[(0,c) for c in all_cases]+[(d,f"sym{e}") for d in DRAWS for e in (20,30,40,50)]
    draw,case=tasks[task]
    out=ROOT/bank/str(draw)
    if (out/(case+".csv")).exists() and (out/(case+".npz")).exists():
        return
    _,src,view,eligible,ann,obs,truth=t.archive(bank)
    digest=ann[case][1];labels=obs[case]
    fixed=fixed_orders(bank,src,eligible)
    if draw:
        directory=MAX/"confirmation"/str(draw)/bank
        proof=t.read(directory/"manifest.json");p=Path(proof["noise_paths"][case])
        assert proof["feature_sha256"]==t.sha(view/"train_features.npy") and proof["test_sha256"]==t.sha(view/"test_targets.npy")
        assert proof["draw"]==draw and proof["bank"]==bank
        digest=proof["annotations"][case]
        assert t.sha(p)==digest and digest!=ann[case][1]
        labels=np.load(p)[eligible]
        for method in ("uherding","released_uherding"):
            p=P/"prototype_paper_controls_20261211/fresh"/str(draw)/bank/"orders"/case/(method+".npz")
            fixed[method]=checked_order(p,eligible,labels)
    else:
        if bank=="byol" and case=="asym40":
            fixed["uherding"]=byol_asym40_order(eligible,labels,digest)
        else:
            fixed["uherding"]=read_order(bank,src,case,"uherding",eligible)
        if bank!="byol" and case.startswith("asym"):
            saved=P/"graph_variance_weight_20261211/released_controls"/bank/"orders"/case/"released_uherding.npz"
            fixed["released_uherding"]=checked_order(saved,eligible,labels)
        else:
            fixed["released_uherding"]=common.released_order(bank,case,eligible,labels)
    direction=P/"provisional_agreement_20261212"/bank
    audit=t.read(direction/"order_audit.json")
    assert audit["eligible_sha256"]==t.sha(src/"inputs/eligible.npy")
    for method in ("agreement_pc","agreement_max"):
        ids=checked_order(direction/"orders"/(method+".npz"),eligible)
        assert audit["arms"][method]["unit_replay"]==1400
        assert hashlib.sha256(eligible[ids].astype("<i8").tobytes()).hexdigest()==audit["arms"][method]["order_sha256"]
        fixed[method]=ids
    assert len(fixed)==8
    geo=MAX/bank/"geometry" if bank=="imagenet50" else PROTO/"confirmation"/bank/"geometry"
    hashes=t.read(geo/"manifest.json")["files"]
    maps={}
    for head in ("local","global"):
        files=[geo/f"{head}_{s}.npy" for s in ("train","test")]
        for p in files: assert t.sha(p)==hashes[p.name]
        maps[head]=tuple(np.load(p,mmap_mode="r") for p in files)
    predict=t.original(False)["predict"]
    budgets=(200,400,800,1400) if draw else tuple(range(100,1401,100))
    out.mkdir(exist_ok=True,parents=True)
    predictions={};records=[]
    for method,order in fixed.items():
        assert len(order)==len(np.unique(order))==1400 and min(order)>=0 and max(order)<len(eligible)
        for b in budgets:
            ids=order[:b];known=labels[ids]
            row=dict(bank=bank,draw=draw,condition=case,budget=b,seed=0,annotation_sha256=digest,
                     method=method,membership_key=membership(eligible[ids],known),test_count=len(truth))
            for head,(train,test) in maps.items():
                y=predict(train,test,ids,known)
                assert y.min()>=0 and y.max()<(50 if bank=="imagenet50" else 100)
                row[head]=100*np.mean(y==truth)
                predictions[f"{method}_{b}_{head}"]=np.asarray(y,dtype=np.uint8)
            records.append(row)
    tmp=out/(case+".pending.npz");np.savez_compressed(tmp,**predictions)
    tmp.replace(out/(case+".npz"))
    write_csv(out/(case+".csv"),records)
    print(bank,draw,case,len(records),"verified memberships",flush=True)


if __name__=="__main__":
    run(sys.argv[1],int(sys.argv[2]))
