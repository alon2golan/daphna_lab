"""A single untouched selector seed. Compare shared regret with both direct parents."""
import hashlib
import json
import sys

import numpy as np

from tasks import HERE,GRID


def jobs():
    for c in ("clean","cifar100n"):
        for bank in ("imagenet50","simclr","byol"):
            if bank!="imagenet50" or c=="clean":yield bank,c,"3"


def paired_histogram(right,control):
    """Each test image is one paired observation over the full learning curve."""
    assert right.shape==control.shape and right.shape[0]==len(GRID)
    count=np.sum(right.astype(np.int64)-control.astype(np.int64),axis=0)
    assert count.min()>=-13 and count.max()<=13
    return np.bincount(count+14,minlength=29)


def bootstrap(hist):
    # Resampling images induces exactly this multinomial on the 29 possible values.
    hist=np.asarray(hist,dtype=np.int64)
    assert len(hist)==29 and hist.min()>=0 and hist.sum()>0
    n=hist.sum()
    values=np.arange(-14,15)*(100./14)
    sample=np.random.default_rng(20261213).multinomial(n,hist/n,size=10000) @ values/n
    lo,hi=np.quantile(sample,[.025,.975])
    return dict(mean_pp=float(hist@values/n),low_pp=float(lo),high_pp=float(hi),n=int(n))


def check():
    rng=np.random.default_rng(87)
    a=rng.integers(0,2,(14,211)).astype(bool)
    b=rng.integers(0,2,a.shape).astype(bool)
    a[0]=b[0]
    h=paired_histogram(a,b)
    np.testing.assert_array_equal(h,paired_histogram(b,a)[::-1])
    np.testing.assert_allclose(bootstrap(h)["mean_pp"],100*(a.mean()-b.mean()),atol=1.e-10)
    assert bootstrap(paired_histogram(a,a))["low_pp"]==0
    assert len(list(jobs()))==len(set(jobs()))==5


def run(i):
    import torch
    from otherball import geometry,SOURCE
    from recheck import PRIOR
    from reseed import seeded,NativeMargin,product
    from stress import link
    from symmetric import HUMAN
    bank,case,seed=list(jobs())[i]
    assert (HERE/"validation.txt").read_text().splitlines()[i].split()==[bank,case,seed]
    if bank!="imagenet50":assert (bank,"cifar100n",seed) in set(jobs())
    seed=int(seed)
    for path,digest in [(PRIOR/"repeat.py","77016bfa6362a14ca747a3a120f521fb1aa199c25b5360761df6ab05e2284a19"),
                        (PRIOR/"canonical.py","113354562413c1f3f649ced302ede2d1cf43434b120dad8f04d1687234f61db0"),
                        (HERE/"run_regret.py","d358687a72da5228b1361fb7837fd55c749fabda6c4d96ceb97c371b3ee7f8ab")]:
        assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
    import run_regret as core
    sys.path.insert(0,str(PRIOR))
    import repeat
    from canonical import Canonical
    out=HERE/"validation"/bank/case
    out.mkdir(parents=True,exist_ok=True)
    repeat.ROOT=out/"eval"
    agent=(repeat.Replay if bank=="imagenet50" else Canonical)(bank,case)
    if case=="cifar100n":assert agent.pin==HUMAN
    core.ROOT=out/"scratch"
    core.native_posterior=seeded(core.native_posterior,seed)
    root=core.ROOT/bank
    link(HERE/bank/"evaluation_manifest.json",root/"evaluation_manifest.json")
    manifest=core.t.read(root/"evaluation_manifest.json")
    assert manifest["annotations"][case][1]==agent.pin
    scan=core.t.read(SOURCE/bank/"order_audit.json")
    assert all(scan[k]==manifest[k] for k in ["feature_sha256","eligible_sha256"])
    orders={}
    ids,rows=repeat.original.geometry_order(bank,"maxherding",agent.eligible)
    orders["maxherding"]=rows,agent.obs[ids]
    name="pc_r085" if bank=="imagenet50" else "pc_r065"
    with np.load(SOURCE/bank/"orders"/(name+".npz")) as h:
        ids,rows=h["local"],h["rows"]
    assert len(set(ids))==len(ids)==1400
    np.testing.assert_array_equal(agent.eligible[ids],rows)
    assert hashlib.sha256(rows.astype("<i8").tobytes()).hexdigest()==scan["arms"][name]["order_sha256"]
    orders["probcover"]=rows,agent.obs[ids]
    for method,arm in [("uherding","margin_max"),("cross_max","cross_max"),("cross_pc","cross_pc")]:
        policy=NativeMargin() if method=="uherding" else product.Product(arm)
        if arm=="cross_pc" and bank=="imagenet50":
            policy.ball_geometry=lambda eligible,nn:geometry(bank,"pc_r085",eligible)
        core.acquire(bank,case,arm,policy)
        with np.load(root/"evaluation"/"orders"/case/(arm+".npz")) as h:
            ids,rows,y=h["local"],h["rows"],h["known"]
        assert len(set(ids))==len(ids)==1400
        np.testing.assert_array_equal(agent.eligible[ids],rows)
        np.testing.assert_array_equal(agent.obs[ids],y)
        parent="probcover" if method=="cross_pc" else "maxherding"
        np.testing.assert_array_equal(orders[parent][0][:100],rows[:100])
        for b in GRID[1:]:
            rec=core.t.read(root/"rounds"/case/arm/f"{b-100:04d}.json")
            assert rec["membership_key"]==core.membership(rows[:b],y[:b])
            assert rec["annotation_sha256"]==agent.pin and not rec["fallback"]
            if method=="uherding":
                assert rec["common_selections"]==100 and rec["native_margin"]
            else:
                assert not np.array_equal(orders[parent][0][:b],rows[:b])
                assert rec["prior_fallbacks"]==0
        orders[method]=rows,y
    saved=[]
    right={m:[] for m in orders}
    for b in GRID:
        predictions={}
        for method,(rows,y) in orders.items():
            pred=agent.predict(rows[:b],y[:b],seed)
            predictions[method]=pred
            if b==100 and method in ("uherding","cross_max","cross_pc"):
                np.testing.assert_array_equal(pred,predictions["probcover" if method=="cross_pc" else "maxherding"])
            right[method].append(pred==agent.truth)
            saved.append(dict(bank=bank,condition=case,seed=seed,budget=b,method=method,
                 annotation_sha256=agent.pin,membership_key=core.membership(rows[:b],y[:b]),
                 test_count=len(pred),mlp=float(100*np.mean(pred==agent.truth)),
                 prediction_sha256=hashlib.sha256(pred.astype("<i8").tobytes()).hexdigest(),
                 device=torch.cuda.get_device_name()))
        repeat.original.write_csv(out/"current.csv",saved)
        print(bank,case,b,"new selection seed",flush=True)
    hist={}
    for candidate,parent in (("cross_max","maxherding"),("cross_pc","probcover")):
        counts=paired_histogram(np.stack(right[candidate]),np.stack(right[parent]))
        hist[candidate]=counts.tolist()
    pending=out/"correctness.pending"
    pending.write_text(json.dumps(hist,indent=2)+"\n")
    pending.replace(out/"correctness.json")
    print(bank,case,"paired bootstrap inputs verified",flush=True)


if __name__=="__main__":
    if len(sys.argv)==1:
        check()
        for row in jobs():print(*row)
    else:run(int(sys.argv[1]))
