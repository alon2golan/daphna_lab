"""Choose a fixed full-pool method using training support, then score all matched seeds."""
import csv
import hashlib
import sys

import numpy as np

from tasks import HERE, GRID, CASES
from recheck import PRIOR
from reseed import product, seeded
from symmetric import HUMAN


def jobs():
    for c in CASES:
        for s in (1,2,0):
            for b in ("imagenet50","byol","simclr"):
                if b=="imagenet50" and c!="clean":continue
                yield b,c,s


def choose(edges,n):
    i,j=edges
    assert min(i.min(),j.min())>=0 and max(i.max(),j.max())<n
    supported=int(np.count_nonzero(np.bincount(j[i!=j],minlength=n)))
    return ("cross_pc" if 2*supported>=n else "chance_margin"),supported


class Adjusted:
    needs_teacher=False
    def setup_max(self,state,nn):
        pass

    def score(self,p,margin,ids,arm):
        from native import worker
        assert arm=="adjusted_max"
        np.testing.assert_allclose(product.binary.chance.uncertainty(p,"uherding"),margin,atol=1.e-6)
        q,diag=product.binary.chance.project(p,"chance_margin")
        w=worker.study.margin_weights(q)
        np.testing.assert_allclose(w,product.binary.chance.uncertainty(p,"chance_margin"),atol=1.e-6)
        return w,dict(adjusted=True,flat=bool(diag["fallback"]))


def check():
    for n in (3,4,5):
        e=np.array([list(range(n))+[1,0],list(range(n))+[0,1]])
        m,s=choose(e,n)
        assert s==2 and m==("cross_pc" if n<=4 else "chance_margin")
        assert choose(np.concatenate([e,e],axis=1),n)==(m,s)
    assert len(list(jobs()))==len(set(jobs()))==15


def run(i):
    import torch
    bank,case,seed=list(jobs())[i]
    assert (HERE/"geometryrule.txt").read_text().splitlines()[i].split()==[bank,case,str(seed)]
    for path,digest in [(PRIOR/"repeat.py","77016bfa6362a14ca747a3a120f521fb1aa199c25b5360761df6ab05e2284a19"),
                        (PRIOR/"canonical.py","113354562413c1f3f649ced302ede2d1cf43434b120dad8f04d1687234f61db0"),
                        (HERE/"run_regret.py","d358687a72da5228b1361fb7837fd55c749fabda6c4d96ceb97c371b3ee7f8ab")]:
        assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
    import run_regret as core
    sys.path.insert(0,str(PRIOR))
    import repeat
    from canonical import Canonical
    repeat.ROOT=HERE/"geometry"/str(seed)
    out=repeat.ROOT/bank/case
    out.mkdir(exist_ok=True,parents=True)
    folder=HERE.parent/"directional_label_weight_20261212"/bank
    meta=core.t.read(folder/"geometry.json")
    manifest=core.t.read(HERE/bank/"evaluation_manifest.json")
    assert meta["radius"]==.65 and meta["eligible_sha256"]==manifest["eligible_sha256"]
    edges=folder/"ball_edges.npy"
    assert core.t.sha(edges)==meta["saved"][edges.name]
    chosen,count=choose(np.load(edges,mmap_mode="r"),manifest["eligible_count"])
    print("Frozen before labels",bank,chosen,count,flush=True)
    agent=(repeat.Replay if bank=="imagenet50" else Canonical)(bank,case)
    assert len(agent.eligible)==manifest["eligible_count"] and agent.pin==manifest["annotations"][case][1]
    if case=="cifar100n":assert agent.pin==HUMAN
    with (HERE/"archive_native.csv").open() as f:
        original={(r["method"],int(r["budget"])):r["membership_key"] for r in csv.DictReader(f)
                  if r["bank"]==bank and r["condition"]==case and r["seed"]=="0" and r["annotation_sha256"]==agent.pin}
    orders={}
    for name in ("maxherding","probcover"):
        ids,rows=repeat.original.geometry_order(bank,name,agent.eligible)
        y=agent.obs[ids]
        for b in GRID:assert core.membership(rows[:b],y[:b])==original[name,b]
        orders[name]=rows,y
    source=HERE/"replicas"/str(seed)/bank/case/"scratch"/bank
    repeat.FOLDER["cross_pc"]="co_coverage_20261212"
    for name in ("uherding",chosen):
        if seed==0:
            label="uherding_replay" if name=="uherding" else name
            rows,y,_=repeat.read(bank,case,label,agent.eligible,agent.obs,agent.pin)
            if name=="uherding":
                for b in GRID:assert core.membership(rows[:b],y[:b])==original[name,b]
        else:
            root=source
            label={"uherding":"margin_max","chance_margin":"adjusted_max","cross_pc":"cross_pc"}[name]
            if name=="chance_margin":
                core.ROOT=out/"scratch"
                root=core.ROOT/bank
                root.mkdir(exist_ok=True,parents=True)
                link=root/"evaluation_manifest.json"
                if not link.exists():link.symlink_to(HERE/bank/link.name)
                assert link.resolve()==(HERE/bank/link.name).resolve()
                core.native_posterior=seeded(core.native_posterior,seed)
                core.acquire(bank,case,label,Adjusted())
            with np.load(root/"evaluation"/"orders"/case/f"{label}.npz") as h:
                ids,rows,y=h["local"],h["rows"],h["known"]
            np.testing.assert_array_equal(agent.eligible[ids],rows)
            np.testing.assert_array_equal(agent.obs[ids],y)
            for b in GRID[1:]:
                rec=core.t.read(root/"rounds"/case/label/f"{b-100:04d}.json")
                assert rec["membership_key"]==core.membership(rows[:b],y[:b])
                assert rec["annotation_sha256"]==agent.pin
                if name=="chance_margin":
                    assert rec["adjusted"] and not rec["fallback"]
                    if b==200:
                        with np.load(root/"rounds"/case/label/"0100.npz") as h:
                            np.testing.assert_array_equal(agent.eligible[h["raw_same_history"]],orders["uherding"][0][100:200])
        assert len(set(rows))==len(rows)==1400
        base="probcover" if name=="cross_pc" else "maxherding"
        np.testing.assert_array_equal(rows[:100],orders[base][0][:100])
        np.testing.assert_array_equal(y[:100],orders[base][1][:100])
        orders[name]=rows,y
    parent="probcover" if chosen=="cross_pc" else "uherding"
    assert not np.array_equal(orders[chosen][0],orders[parent][0])
    saved=[]
    for b in GRID:
        predictions={}
        for name,(rows,y) in orders.items():
            pred=agent.predict(rows[:b],y[:b],seed)
            predictions[name]=pred
            if b==100 and name in ("uherding",chosen):
                np.testing.assert_array_equal(pred,predictions["maxherding" if name=="uherding" else parent])
            saved.append(dict(bank=bank,condition=case,seed=seed,budget=b,method=name,
                              chosen=chosen,parent=parent,supported=count,eligible=len(agent.eligible),
                              annotation_sha256=agent.pin,membership_key=core.membership(rows[:b],y[:b]),
                              test_count=len(pred),mlp=float(100*np.mean(pred==agent.truth)),
                              prediction_sha256=hashlib.sha256(pred.astype("<i8").tobytes()).hexdigest(),
                              device=torch.cuda.get_device_name()))
        repeat.original.write_csv(out/"current.csv",saved)
        print(bank,case,seed,chosen,b,"matched four arms",flush=True)


if __name__=="__main__":
    check()
    if len(sys.argv)==1:
        for item in jobs():print(*item)
    else:run(int(sys.argv[1]))
