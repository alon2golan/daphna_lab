"""Extend calibrated ProbCover without revisiting the fitted prefixes."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy import sparse

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"extra"))
from readouts import CASES,P,archive,prefixes,vote,write
from calibrate import REFERENCE,load

EXTRA=tuple(range(1500,2001,100))


def extend(bank):
    t,membership,src,view,eligible,ann,obs,truth=archive(bank)
    source=REFERENCE/bank
    dest=ROOT/bank
    dest.mkdir(exist_ok=True)
    meta=t.read(source/"geometry.json")
    assert meta["bank"]==bank and meta["radius"]==.50 and meta["realized_purity"]>=.95
    assert t.sha(src/"inputs/eligible.npy")==meta["eligible_sha256"]
    assert t.sha(source/"graph.npz")==meta["graph_sha256"]
    assert t.read(src/"inputs/provenance.json")["sha256"]["train.features"]==meta["feature_sha256"]
    np.testing.assert_array_equal(np.load(source/"eligible.npy"),eligible)
    graph=sparse.load_npz(source/"graph.npz").tocsr()
    assert graph.has_canonical_format and graph.diagonal().all() and graph.data.all()
    edges=np.stack(graph.nonzero())
    selector=load(t,"select_order","5267ef4da7640ff06abcbd4e7411ed8121ed1ec9a0607c505bd7c80d4ead0e06")
    pc,original,_=selector.selectors()
    saved=source/"orders/pc_calibrated.npz"
    with np.load(saved,allow_pickle=False) as f:
        ids=f["local"]
        assert len(ids)==len(np.unique(ids))==1400
        np.testing.assert_array_equal(f["rows"],eligible[ids])
    for b in EXTRA:
        batch=pc.query(original,None,edges,ids,np.ones(len(eligible)))
        ids=np.r_[ids,batch]
        assert len(ids)==len(np.unique(ids))==b and ids.min()>=0 and ids.max()<len(eligible)
    p=dest/"pc_calibrated.npz"
    pc.save_npz(p,local=ids,rows=eligible[ids])
    folder=P/"prototype_transfer_20261211/confirmation"/bank/"geometry"
    manifest=t.read(folder/"manifest.json")
    assert manifest["test_count"]==len(truth)==10000 and manifest["bank"]==bank
    maps={}
    for head in ("local","global"):
        files=[folder/f"{head}_{part}.npy" for part in ("train","test")]
        for path in files:
            assert t.sha(path)==manifest["files"][path.name]
        maps[head]=tuple(np.load(path,mmap_mode="r") for path in files)
        assert len(maps[head][0])==len(eligible) and len(maps[head][1])==len(truth)
    meta.update(original_order_sha256=t.sha(saved),order_sha256=t.sha(p),maps=manifest["files"],
        source=str(src),view=str(view),annotations={c:ann[c][1] for c in CASES})
    (dest/"calibration.json").write_text(json.dumps(meta,indent=2)+"\n")
    frozen=t.original(False)
    train,test=[frozen["unit"](np.load(view/f"{s}_features.npy",mmap_mode="r")) for s in ("train","test")]
    near=prefixes(train,test,ids)
    rows=[]
    for c in CASES:
        observed=obs[c][ids]
        for b in (1400,*EXTRA):
            known=observed[:b]
            votes=known[near[b]]
            r=dict(bank=bank,method="pc_calibrated",condition=c,budget=b,seed=0,draw=0,
                membership_key=membership(eligible[ids[:b]],known),annotation_sha256=ann[c][1],
                fitted_count=b,radius=.50,test_count=len(truth),five_nn=100*np.mean(vote(votes)==truth),
                one_nn=100*np.mean(votes[:,0]==truth))
            for head,(a,z) in maps.items():
                r[head]=100*np.mean(frozen["predict"](a,z,ids[:b],known)==truth)
            rows.append(r)
    write(dest/"readouts.csv",rows)
    print(bank,"10 overlap checks and 60 extension rows measured",flush=True)


if __name__=="__main__":
    bank=sys.argv[1]
    assert bank in ("byol","simclr")
    if len(sys.argv)==2:
        extend(bank)
    else:
        from native_fit import fit,JOBS
        fit(bank,JOBS[int(sys.argv[2])],output=ROOT,budgets=EXTRA)
