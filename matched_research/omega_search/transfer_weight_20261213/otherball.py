"""Change only the target weight on an audited plain ProbCover radius graph."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy import sparse
from ambiguity import product,TwoVote
from selfvote import OwnVote
from stress import link
from tasks import HERE,GRID

ARMS=("cross_pc","joint_pc","regret_pc","direct_pc","sharedgini_pc")
SOURCE=HERE/"radii/scan"


def jobs():
    for arm in ARMS:
        yield "imagenet50","clean","pc_r090",arm
    for arm in ARMS[3:]:
        yield "imagenet50","clean","pc_r085",arm


def geometry(bank,name,eligible):
    root=SOURCE/bank
    scan=json.loads((root/"order_audit.json").read_text())
    info=scan["arms"][name]
    assert info["radius"]==int(name[-3:])/100 and info["count"]==1400
    src=HERE.parent/"radius_product_20261212"/bank/"graph.npz" if (bank,name)==("imagenet50","pc_r085") else root/(name+".npz")
    if (bank,name)==("byol","pc_r070"):
        # This graph was rebuilt from the pinned training distances in nearball.py.
        digest="8dbe4baf1bd717c570edf8d490848559d768cb2d1a8a000dd6deea961257afd6"
    else:
        digest=info["graph_sha256"]
    assert hashlib.sha256(src.read_bytes()).hexdigest()==digest
    graph=sparse.load_npz(src).tocsr()
    assert graph.has_canonical_format and graph.diagonal().all() and graph.nnz==info["edges"]
    assert graph.shape==(len(eligible),len(eligible))
    with np.load(root/"orders"/(name+".npz")) as h:
        ids,rows=h["local"],h["rows"]
    np.testing.assert_array_equal(eligible[ids],rows)
    assert hashlib.sha256(rows.astype("<i8").tobytes()).hexdigest()==info["order_sha256"]
    # Independent integer greedy verification. Every target gets removed once.
    gain=np.diff(graph.indptr).copy()
    active=np.ones(len(eligible),dtype=bool)
    rev=graph.T.tocsr()
    for i in ids:
        assert i==gain.argmax() and gain[i]>0
        targets=graph.indices[graph.indptr[i]:graph.indptr[i+1]]
        fresh=targets[active[targets]]
        assert len(fresh)==gain[i]
        active[fresh]=False
        gain-=np.bincount(rev[fresh].indices,minlength=len(active)).astype(gain.dtype)
    assert int(active.sum())==info["uncovered"]
    return ids[:100].copy(),np.stack(graph.nonzero()).astype(np.int64)


class Radius(product.Product):
    def __init__(self,arm):
        self.arm=arm
        self.needs_teacher=arm in ("cross_pc","regret_pc")

    def score(self,p,margin,ids,arm,votes=None):
        if arm=="joint_pc":
            return product.binary.Cover.score(self,p,margin,ids,arm)
        if arm=="regret_pc":
            w,h=product.regret.score(p,votes,arm)
            return w,dict(mean_vote_share=float(h.mean()),prior_fallbacks=self.stats["fallback"])
        return super().score(p,margin,ids,arm,votes)


def run(i,group="otherball"):
    spec=[tuple(s.split()) for s in (HERE/(group+".txt")).read_text().splitlines()]
    if group=="otherball":assert spec==list(jobs())
    bank,case,r,arm=spec[i]
    assert arm in ARMS and len(set(spec))==len(spec)
    if bank!="imagenet50":assert (bank,"cifar100n",r,arm) in spec
    assert hashlib.sha256((HERE/"run_regret.py").read_bytes()).hexdigest()=="d358687a72da5228b1361fb7837fd55c749fabda6c4d96ceb97c371b3ee7f8ab"
    import run_regret as core
    root=HERE/"otherball"/r
    link(HERE/"archive_native.csv",root/"archive_native.csv")
    link(HERE/bank/"evaluation_manifest.json",root/bank/"evaluation_manifest.json")
    scan=core.t.read(SOURCE/bank/"order_audit.json")
    manifest=core.t.read(HERE/bank/"evaluation_manifest.json")
    assert all(scan[k]==manifest[k] for k in ["feature_sha256","eligible_sha256"])
    policy={"direct_pc":OwnVote,"sharedgini_pc":TwoVote}.get(arm,Radius)(arm)
    policy.ball_geometry=lambda eligible,nn:geometry(bank,r,eligible)
    core.ROOT,core.ARMS=root,ARMS
    core.acquire(bank,case,arm,policy)
    core.run(bank,case,arm,"full")
    from csv import DictReader
    with (root/bank/"native"/f"{case}_{arm}.csv").open() as f:
        rows=sorted(DictReader(f),key=lambda v:int(v["budget"]))
    with (SOURCE/bank/"accuracy.csv").open() as f:
        ref={int(v["budget"]):v for v in DictReader(f) if v["condition"]==case and v["method"]==r}
    assert tuple(int(row["budget"]) for row in rows)==GRID
    for b,row in zip(GRID,rows):
        assert row["annotation_sha256"]==ref[b]["annotation_sha256"]
        assert (row["membership_key"]==ref[b]["membership_key"])==(b==100)
    print(bank,r,case,arm,"verified control, cold start and 13 changes")


if __name__=="__main__":
    if len(sys.argv)==1:
        for v in jobs():print(*v)
    else:run(int(sys.argv[1]))
