"""Rank plain ProbCover radius orders by the same 300-epoch MLP used for acquisition studies."""
import csv
import hashlib
import importlib.util
import json
import sys

import numpy as np

from extend import EVAL
from stress import link
from symmetric import scores, HUMAN
from tasks import HERE, BANKS, GRID, CASES

ROOT=HERE/"radii"
SOURCE=ROOT/"scan" if (ROOT/"scan").exists() else HERE.parent/"radius_screen_20261212"
EXISTING={"byol":{50,60,65},"simclr":{50,65},"imagenet50":{65,85}}
PRIORITY={"byol":(55,70,75),"simclr":(60,70,75),"imagenet50":(80,90,75)}


def jobs():
    full={}
    for bank in BANKS:
        audit=json.loads((SOURCE/bank/"order_audit.json").read_text())
        available={round(100*r["radius"]) for r in audit["arms"].values() if r["count"]==1400}
        assert set(PRIORITY[bank])<=available and EXISTING[bank]<=available
        full[bank]=list(PRIORITY[bank])+sorted(available-EXISTING[bank]-set(PRIORITY[bank]))
    assert sum(map(len,full.values()))==24
    for case in CASES:
        for i in range(max(map(len,full.values()))):
            for bank in ("imagenet50","byol","simclr"):
                if i>=len(full[bank]) or case=="cifar100n" and bank=="imagenet50":continue
                yield bank,case,f"pc_r{full[bank][i]:03d}"


def evaluator():
    assert hashlib.sha256(EVAL.read_bytes()).hexdigest()=="9286d9f853fa15b75eb79875519d78ee8469046c4c3b2988b96348dd0a38f92a"
    spec=importlib.util.spec_from_file_location("plain_evaluator",EVAL)
    ev=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    ev.ROOT=ROOT
    return ev


def run(i):
    bank,case,arm=list(jobs())[i]
    assert (HERE/"radiusmlp.txt").read_text().splitlines()[i].split()==[bank,case,arm]
    if bank!="imagenet50":assert all((bank,c,arm) in list(jobs()) for c in CASES)
    ev=evaluator()
    _,src,view,eligible,ann,obs,truth=ev.t.archive(bank)
    if bank!="imagenet50":assert ann["cifar100n"][1]==HUMAN
    srcdata=SOURCE/bank
    audit=ev.t.read(srcdata/"order_audit.json")
    rec=audit["arms"][arm]
    assert audit["bank"]==bank and rec["count"]==1400 and rec["radius"]==int(arm[-3:])/100
    assert audit["eligible_sha256"]==ev.t.sha(src/"inputs/eligible.npy")
    assert audit["feature_sha256"]==ev.t.sha(view/"train_features.npy")
    with np.load(srcdata/"orders"/(arm+".npz"),allow_pickle=False) as h:
        ids,rows=h["local"],h["rows"]
    assert len(set(ids))==len(ids)==1400 and ids.min()>=0 and ids.max()<len(eligible)
    np.testing.assert_array_equal(eligible[ids],rows)
    assert hashlib.sha256(rows.astype("<i8").tobytes()).hexdigest()==rec["order_sha256"]
    y=obs[case][ids]
    with (srcdata/"accuracy.csv").open() as f:
        reference={int(v["budget"]):v for v in csv.DictReader(f) if v["method"]==arm and v["condition"]==case}
    assert sorted(reference)==list(GRID)
    for b,r in reference.items():
        assert r["bank"]==bank and r["seed"]=="0" and r["annotation_sha256"]==ann[case][1]
        assert int(r["test_count"])==len(truth) and r["membership_key"]==ev.membership(rows[:b],y[:b])
    folder=ROOT/bank
    link(HERE/"archive_native.csv",ROOT/"archive_native.csv")
    link(HERE/bank/"evaluation_manifest.json",folder/"evaluation_manifest.json")
    order=folder/"evaluation"/"orders"/case/(arm+".npz")
    order.parent.mkdir(parents=True,exist_ok=True)
    if not order.exists():
        tmp=order.with_suffix(".tmp.npz")
        np.savez(tmp,local=ids,rows=rows,known=y)
        tmp.replace(order)
    with np.load(order,allow_pickle=False) as h:
        for name,actual in (("local",ids),("rows",rows),("known",y)):
            np.testing.assert_array_equal(h[name],actual)
    ev.fit(bank,arm,case,"full")
    native=scores(folder/"native"/f"{case}_{arm}.csv")
    assert sorted(native)==list(GRID)
    for b,r in native.items():
        assert all(r[k]==reference[b][k] for k in ("annotation_sha256","membership_key","seed","method","bank","condition","test_count"))
    print(bank,case,arm,"14 native MLP checkpoints verified")


if __name__=="__main__":
    if len(sys.argv)==1:
        for row in jobs():print(*row)
    else:run(int(sys.argv[1]))
