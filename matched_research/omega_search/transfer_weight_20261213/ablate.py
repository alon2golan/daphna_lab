"""One-factor deletion from the paired, existing Shared Prototype Regret histories."""
import csv
import hashlib
import sys

import numpy as np
from tasks import HERE,GRID
from symmetric import HUMAN


def jobs():
    for seed in ("1","2"):
        for key in ("max","pc"):
            for case in ("clean","cifar100n"):
                for bank in ("byol","simclr","imagenet50"):
                    if bank=="imagenet50" and (case!="clean" or key=="pc"):continue
                    yield bank,case,seed,"regret_"+key


def third_seed():
    for b,c,s,m in jobs():
        if s=="1" and m=="regret_max":yield b,c,"3",m


def run(i,extra=False):
    import torch
    from recheck import PRIOR
    from reseed import seeded,product
    from stress import link
    manifest=list(third_seed() if extra else jobs())
    frozen=(HERE/("followmax.txt" if extra else "ablate.txt")).read_text().splitlines()
    assert frozen==[" ".join(j) for j in manifest]
    bank,case,s,m=manifest[i]
    if bank!="imagenet50":assert (bank,"cifar100n",s,m) in manifest
    seed=int(s)
    ref="probcover" if m.endswith("_pc") else "maxherding"
    arm=m.replace("regret","cross")
    for path,pin in [(PRIOR/"repeat.py","77016bfa6362a14ca747a3a120f521fb1aa199c25b5360761df6ab05e2284a19"),
                     (PRIOR/"canonical.py","113354562413c1f3f649ced302ede2d1cf43434b120dad8f04d1687234f61db0"),
                     (HERE/"run_regret.py","d358687a72da5228b1361fb7837fd55c749fabda6c4d96ceb97c371b3ee7f8ab")]:
        assert hashlib.sha256(path.read_bytes()).hexdigest()==pin
    import run_regret as core
    sys.path.insert(0,str(PRIOR))
    import repeat
    from canonical import Canonical

    class Unshared(product.Product):
        def score(self,p,margin,ids,name,votes=None):
            assert self.arm==arm and name==m and self.needs_teacher and votes is not None
            w,_=product.regret.score(p,votes,name)
            return w,dict(prior_fallbacks=self.stats["fallback"])

    out=HERE/"ablate"/s/bank/case/m
    out.mkdir(parents=True,exist_ok=True)
    repeat.ROOT=out/"eval"
    agent=(repeat.Replay if bank=="imagenet50" else Canonical)(bank,case)
    if case=="cifar100n":assert agent.pin==HUMAN
    comparison=HERE/"validation" if extra else HERE/"geometry"/s
    with (comparison/bank/case/"current.csv").open() as f:
        parents={int(r["budget"]):r for r in csv.DictReader(f) if r["method"]==ref}
    assert tuple(sorted(parents))==GRID
    prior=(comparison if extra else HERE/"replicas"/s)/bank/case/"scratch"/bank
    original=core.t.read(prior/"rounds"/case/arm/"0100.json")
    assert original["annotation_sha256"]==agent.pin
    core.ROOT=out/"scratch"
    core.native_posterior=seeded(core.native_posterior,seed)
    root=core.ROOT/bank
    link(HERE/bank/"evaluation_manifest.json",root/"evaluation_manifest.json")
    core.acquire(bank,case,m,Unshared(arm))
    with np.load(root/"evaluation"/"orders"/case/(m+".npz")) as h:
        ids,rows,y=h["local"],h["rows"],h["known"]
    assert len(set(ids))==len(rows)==1400
    np.testing.assert_array_equal(agent.eligible[ids],rows)
    np.testing.assert_array_equal(agent.obs[ids],y)
    saved=[]
    for b in GRID:
        base=parents[b]
        assert int(base["seed"])==seed and base["annotation_sha256"]==agent.pin
        k=core.membership(rows[:b],y[:b])
        if b==100:
            assert k==base["membership_key"]
        else:
            r=core.t.read(root/"rounds"/case/m/f"{b-100:04d}.json")
            assert r["membership_key"]==k and r["annotation_sha256"]==agent.pin
            assert not r["fallback"] and r["prior_fallbacks"]==0
            if b==200:
                np.testing.assert_allclose(original["mean_factor"],r["mean_weight"],atol=1.e-7,rtol=0)
                np.testing.assert_allclose(original["temperature"],r["temperature"],atol=1.e-7,rtol=0)
        pred=agent.predict(rows[:b],y[:b],seed)
        digest=hashlib.sha256(pred.astype("<i8").tobytes()).hexdigest()
        if b==100:assert digest==base["prediction_sha256"]
        saved.append(dict(bank=bank,condition=case,method=m,parent=ref,seed=seed,budget=b,
            membership_key=k,annotation_sha256=agent.pin,test_count=len(pred),
            mlp=float(100*np.mean(pred==agent.truth)),prediction_sha256=digest,device=torch.cuda.get_device_name(),
            first_factor=original["mean_factor"],first_weight=r["mean_weight"] if b==200 else ""))
        repeat.original.write_csv(out/"current.csv",saved)
        print(bank,case,s,m,b,"paired ablation",flush=True)


if __name__=="__main__":
    if len(sys.argv)==1:
        assert len(set(jobs()))==18
        for job in jobs():print(*job)
    else:run(int(sys.argv[1]))
