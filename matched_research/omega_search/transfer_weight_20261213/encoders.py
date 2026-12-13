"""Stage new eligible geometry and replay both unit selectors before testing the frozen weight."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import load_npz

from tasks import HERE,GRID,CASES

EXTRA=("barlow","moco")
ROOT=HERE/"other"
REFERENCE=("probcover","maxherding","uherding")
TRAIN={
    "barlow":"dbd9248206dc68127ec7eb0665fc6d1c4c7e7d5fd09f93d98be62154465f3846",
    "moco":"77da9a219ef15bb11aba801bfed38a06971e83a204ca383bd07702216be9771b",
}
TEST={
    "barlow":"49652980b0960d5da52ff107dd58607c8735caa89c86831c12e14c23c6e7b621",
    "moco":"42ca2353b3203126eba93526ce2042df762eb73884e032a88731533957c84419",
}
PC_PIN="1752cae4a82b87f5d9c80c61f6e059a5bc2f021e9f0ffc88eb57ccbb33e02b17"


def jobs():
    for case in CASES:
        for bank in EXTRA:
            for arm in ("cross_pc","cross_max"):
                yield bank,case,arm


def runner():
    assert hashlib.sha256((HERE/"run_regret.py").read_bytes()).hexdigest()=="d358687a72da5228b1361fb7837fd55c749fabda6c4d96ceb97c371b3ee7f8ab"
    import run_regret as core
    core.t.CASES=core.base.CASES
    return core


def prepare(bank):
    core=runner()
    t=core.t
    _,src,view,eligible,ann,obs,truth=t.archive(bank)
    raw=np.load(view/"train_features.npy",mmap_mode="r")
    assert len(raw)==len(eligible)==45000 and len(truth)==10000
    loc=src/"geometry"
    proof=t.read(loc/"identity.json")
    assert proof["radius_distance"]==.65 and proof["radius"]==t.sha(loc/"radius.npz")
    assert proof["eligible_sha"]==t.sha(src/"inputs/eligible.npy")
    assert (proof["feature_sha"],proof["test_sha"])==(TRAIN[bank],TEST[bank])
    assert proof["rbf"]==t.read(loc/"cache/cache.json")["rbf_sha256"]
    assert proof["first_sha"]==t.sha(loc/"cache/first.npy")
    folder=ROOT/bank
    folder.mkdir(parents=True,exist_ok=True)
    archive={}
    with (ROOT/"archive_native.csv").open() as f:
        for r in csv.DictReader(f):
            if r["bank"]!=bank:continue
            assert r["seed"]=="0" and r["annotation_sha256"]==ann[r["condition"]][1]
            archive[r["condition"],r["method"],int(r["budget"])]=r["membership_key"]
    assert len(archive)==len(CASES)*len(REFERENCE)*len(GRID)
    orders={}
    for m in REFERENCE:
        for c in CASES:
            with np.load(src/"orders"/(c if m=="uherding" else "geometry")/(m+".npz")) as d:
                ids=d["local"][:1400]
                assert len(set(ids))==1400
                np.testing.assert_array_equal(d["rows"][:1400],eligible[ids])
                if m=="uherding":np.testing.assert_array_equal(d["known"][:1400],obs[c][ids])
            for b in GRID:
                assert archive[c,m,b]==core.membership(eligible[ids[:b]],obs[c][ids[:b]])
            if m!="uherding":orders[m]=ids
            else:np.testing.assert_array_equal(ids[:100],orders["maxherding"][:100])
    pc=core.load(core.PC,"original_probcover",PC_PIN)
    release,_=pc.selectors()
    graph=load_npz(loc/"radius.npz").tocsr()
    assert graph.has_canonical_format and graph.diagonal().all() and graph.nnz==proof["edges"]
    edges=np.stack(graph.nonzero())
    fraction=float(np.mean(graph.getnnz(axis=0)>1))
    ones=np.ones(len(eligible))
    state=core.Continuation(loc/"cache")
    np.testing.assert_array_equal(np.load(loc/"cache/first.npy"),orders["maxherding"][:100])
    for b in range(0,1400,100):
        previous=orders["probcover"][:b]
        np.testing.assert_array_equal(pc.query(release,None,edges,previous,ones),orders["probcover"][b:b+100])
        if b:
            np.testing.assert_array_equal(state.query(ones)[0],orders["maxherding"][b:b+100])
    print(bank,"Matched all reference histories and both ordered unit replays",flush=True)
    near=t.neighbors(raw)
    assert near.shape==(45000,13) and not (near==np.arange(len(raw))[:,None]).any()
    # The second argument is a single training placeholder. No test vector is used.
    embed=t.original(False)["feature_banks"](raw,raw[:1],near)["local"][0]
    assert np.isfinite(embed).all() and embed.shape==raw.shape
    for name,x in (("neighbors",near),("local_train",embed)):
        np.save(folder/(name+".npy"),x)
    audit=dict(bank=bank,eligible_count=len(eligible),test_count=len(truth),eligible_sha256=proof["eligible_sha"],
               test_targets_sha256=t.sha(view/"test_targets.npy"),test_features_sha256=t.sha(view/"test_features.npy"),
               feature_sha256=t.sha(view/"train_features.npy"),source=str(src),annotations={c:(str(f),h) for c,(f,h) in ann.items()},
               local_hash=t.sha(folder/"local_train.npy"),neighbor_hash=t.sha(folder/"neighbors.npy"),
               supported=fraction,chosen_parent="probcover" if fraction>=.5 else "maxherding",
               reference_memberships=len(archive),replay=1400,geometry=proof)
    core.base.save(folder/"evaluation_manifest.json",audit)
    print(bank,"Prepared",fraction,flush=True)


def geometry(bank,src,view,eligible,scope,external):
    folder=ROOT/bank
    loc=src/"geometry"
    t=core.t
    meta=t.read(folder/"evaluation_manifest.json")
    assert meta["replay"]==1400 and t.sha(folder/"local_train.npy")==meta["local_hash"]
    assert meta["geometry"]==t.read(loc/"identity.json")
    assert t.sha(folder/"neighbors.npy")==meta["neighbor_hash"]
    near=np.load(folder/"neighbors.npy")
    embed=np.load(folder/"local_train.npy",mmap_mode="r")
    if scope=="max":
        state=core.Continuation(loc/"cache")
        external.setup_max(state,near)
        ids=np.load(loc/"cache/first.npy")
        def select(hist,w,old):
            previous=core.base.raw_state(state).query(old)[0]
            return state.query(w)[0],previous
        def restore(extra):
            for row in extra:state.add(row)
    else:
        assert scope=="pc"
        pin=meta["geometry"]["radius"]
        assert t.sha(loc/"radius.npz")==pin
        edges=np.stack(load_npz(loc/"radius.npz").tocsr().nonzero())
        pc=core.load(core.PC,"original_probcover",PC_PIN)
        original,_=pc.selectors()
        weighted=external.setup(pc,edges,near)
        ones=np.ones(len(eligible))
        with np.load(src/"orders/geometry/probcover.npz") as d:ids=d["local"][:100]
        np.testing.assert_array_equal(pc.query(original,weighted,edges,np.empty(0,int),ones),ids)
        def select(hist,w,old):
            parent=pc.query(original,None,edges,hist,ones)
            pick=pc.query(original,weighted,edges,hist,w)
            return np.asarray(pick),np.asarray(parent)
        def restore(extra):pass
    return ids,near,embed,select,restore


if __name__=="__main__":
    if len(sys.argv)==1:
        import pandas as pd
        tables=[]
        for key in EXTRA:
            a=pd.read_csv(HERE.parent/"adaptive_coverage/split_20261208/exports"/key/"accuracy.csv")
            mask=a.condition.isin(CASES)&a.budget.isin(GRID)&a.method.isin(REFERENCE)
            tables.append(a[mask].assign(bank=key))
        reference=pd.concat(tables)
        assert len(reference)==2*len(CASES)*3*14 and reference.mlp.notna().all()
        assert not reference.duplicated(["bank","condition","method","budget"]).any()
        reference.to_csv(HERE/"other_controls.csv",index=False)
        for row in jobs():print(*row)
    else:
        from ambiguity import product
        i=int(sys.argv[1])
        bank,case,arm=list(jobs())[i]
        assert (HERE/"encoders.txt").read_text().splitlines()[i].split()==[bank,case,arm]
        product.check()
        core=runner()
        core.ROOT,core.ARMS,core.geometry=ROOT,product.ARMS,geometry
        candidate=product.Product(arm)
        core.run(bank,case,arm,"screen",external=candidate)
        core.run(bank,case,arm,"full",external=candidate)
