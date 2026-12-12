"""Replay archived Tiny ImageNet selections using original BYOL embeddings."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
P=Path("/cs/labs/daphna/tomn/projects")
ARCH=P/"prototype_maxherding_20261211"
sys.path[:0]=[str(HERE.parent/"extra"),str(ARCH)]
from readouts import prefixes,vote,write
import maxhead as base

TINY=base.TINY
CASES=("clean","sym20","sym30","sym40","sym50")
METHODS=("maxherding","uherding","probcover","pc_calibrated")
BUDGETS=tuple(range(100,1401,100))
NAME="tinyimagenet"


def check():
    sha=base.t.sha
    assert sha(ARCH/"maxhead.py")=="6ca2a7f57098b13b6eece3f7a10612cf36a4e19521c6c18d89fad96b4abb4f1a"
    assert sha(TINY/"manifest.json")=="2b1609187612692cad897638df4f066f810f8a702ec20f3cc928e76025d618d7"
    assert sha(TINY/"radius.json")=="558c288710487c311fb5c31134138bfead9f09942399f6347d01316613f643f8"
    assert base.t.read(TINY/"manifest.json")["noise_stream"]==[0,1]
    r=base.t.read(TINY/"radius.json")
    assert r["radius"]==max(d for d,p in r["purity_curve"] if p>=.95)==.40


def measure():
    check()
    x,test,samples,eligible,maxids,observed,hashes=base.tiny()
    validation,truth=samples["official_test"]
    assert len(truth)==10000 and len(eligible)==90000
    assert set(observed)==set(CASES)
    frozen=base.t.original(False)
    maps,proof=base.feature_banks(NAME,x,test,frozen)
    previous=base.t.read(ARCH/NAME/"audit.json")
    assert proof["neighbor_hash"]==previous["neighbor_hash"]
    assert hashes==previous["annotations"]
    z,v=frozen["unit"](x),frozen["unit"](test[validation])
    with (ARCH/NAME/"references.csv").open() as f:
        original={(r["method"],r["condition"],int(r["budget"])):r for r in csv.DictReader(f)
                  if r["sample"]=="official_test"}
    proof.update(bank=NAME,annotations=hashes,eligible_count=len(z),test_count=len(v),
                 protocol=base.t.PINS,order_hashes={})
    rows=[]
    for method in METHODS:
        for case in CASES:
            if method=="uherding" or case=="clean":
                name=method+"_"+case if method=="uherding" else method
                path=TINY/"orders"/(name+".npz")
                proof["order_hashes"][name]=base.t.sha(path)
                with np.load(path,allow_pickle=False) as f:
                    ids=f["local"]
                    assert len(ids)==len(np.unique(ids))==1400 and ids.min()>=0 and ids.max()<len(z)
                    np.testing.assert_array_equal(eligible[ids],f["rows"])
                    if method=="uherding":
                        np.testing.assert_array_equal(f["known"],observed[case][ids])
                        np.testing.assert_array_equal(ids[:100],maxids[:100])
                near=prefixes(z,v,ids)
            for b in BUDGETS:
                labels=observed[case][ids[:b]]
                key=base.membership(eligible[ids[:b]],labels)
                ref=original[method,case,b]
                assert ref["membership_key"]==key and ref["annotation_sha256"]==hashes[case]
                votes=labels[near[b]]
                nn=100*np.mean(votes[:,0]==truth)
                assert abs(nn-float(ref["one_nn_overall"]))<=.020001
                row=dict(bank=NAME,method=method,condition=case,budget=b,seed=0,draw=0,
                    membership_key=key,annotation_sha256=hashes[case],fitted_count=b,test_count=len(truth),
                    radius={"probcover":.65,"pc_calibrated":.4}.get(method,""),one_nn=nn,
                    five_nn=100*np.mean(vote(votes)==truth))
                for head in ("local","global"):
                    train,heldout=maps[head]
                    pred=frozen["predict"](train,heldout[validation],ids[:b],labels)
                    row[head]=100*np.mean(pred==truth)
                rows.append(row)
            write(HERE/"readouts.csv",rows)
            print(method,case,len(rows),flush=True)
    (HERE/"audit.json").write_text(json.dumps(proof,indent=2)+"\n")


def native(index):
    check()
    import tiny_native as fitted
    path=ARCH/"tiny_native.py"
    assert base.t.sha(path)=="65d55806c6529b0d6926830eca0f4aee7a456c3d9d1594acc188e135d6931840"
    # Run the original all-label recipe. Only the list of measured budgets differs.
    source=path.read_text()
    before="for b in [100,400,800,1400]:"
    assert source.count(before)==1
    ns=dict(fitted.__dict__)
    exec(compile(source.replace(before,"for b in range(100,1401,100):"),str(path),"exec"),ns)
    ns["ROOT"]=HERE
    # The old task list has a fifth selector (TypiClust) outside this comparison.
    condition,offset=divmod(index,4)
    assert 0<=condition<len(CASES)
    ns["fit"](condition*5+offset)
    print(CASES[condition],METHODS[offset],"14 native checkpoints",flush=True)


if __name__=="__main__":
    if len(sys.argv)==1:
        measure()
    else:
        native(int(sys.argv[1]))
