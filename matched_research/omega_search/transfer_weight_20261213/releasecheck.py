"""Repeat the released selector with fresh candidate, acquisition and evaluation seeds."""
import hashlib
import json
import sys
import numpy as np

from recheck import PRIOR
from vote import HERE,LIB,product,route_byol,hook,NEAR,digest,SINGLE
from tasks import GRID,CASES
from symmetric import HUMAN

PLAIN="released_uherding"
FIRST=("either_release",)


def jobs():
    for name in (PLAIN,*FIRST):
        for seed in (1,2):
            yield "imagenet50","clean",str(seed),name
    for case in CASES:
        for seed in (1,2):
            for bank in ("byol","simclr"):
                yield bank,case,str(seed),PLAIN


def setup(bank,case,seed,name):
    import torch
    for file,pin in [("repeat","77016bfa6362a14ca747a3a120f521fb1aa199c25b5360761df6ab05e2284a19"),
                     ("canonical","113354562413c1f3f649ced302ede2d1cf43434b120dad8f04d1687234f61db0")]:
        assert hashlib.sha256((PRIOR/(file+".py")).read_bytes()).hexdigest()==pin
    work=HERE/("validation_u" if seed==3 else "releasecheck")/str(seed)/name
    sys.path.insert(0,str(PRIOR))
    import repeat
    repeat.ROOT=work/"eval"
    from canonical import Canonical
    agent=(repeat.Replay if bank=="imagenet50" else Canonical)(bank,case)
    prior=LIB/"classifier_leverage_20261212"
    sys.path[:]=[str(prior)]+[p for p in sys.path if str(HERE)!=p]
    lab=product.binary.pinned(prior/"study.py","b606a888ac474ce3c728ed08e1a7f43acba49b817a9ad72bfa81c9b04ea7cdeb","release_repeat")
    lab.ROOT=work/"acquire"
    lab.ROOT.mkdir(parents=True,exist_ok=True)
    if bank=="byol":route_byol(lab,case)
    job=lab.Experiment(bank,case)
    data=work/bank/case
    data.mkdir(parents=True,exist_ok=True)
    assert seed in (1,2,3) and agent.pin==job.annotation
    if seed==3:assert name==PLAIN
    if case=="cifar100n":assert agent.pin==HUMAN
    np.testing.assert_array_equal(agent.eligible,job.eligible)
    np.testing.assert_array_equal(agent.truth,job.truth)
    # All training probes must come from this seed. Never read an archived seed-zero fit.
    job.prior_rounds=work/"no_previous_probe"
    assert not job.prior_rounds.exists()
    cfg=job.cfg.clone()
    cfg.defrost()
    cfg.RNG_SEED=seed
    job.cfg=cfg
    original=lab.worker.evaluate.calibrated_margin
    def checked(x,unit,rows,y,cfg,folder):
        assert cfg.RNG_SEED==seed and not (folder/"best.pt").is_file()
        answer=original(x,unit,rows,y,cfg,folder)
        checkpoint=torch.load(folder/"best.pt",weights_only=True,map_location="cpu")
        assert checkpoint["seed"]==seed and checkpoint["trained_epochs"]==300
        return answer
    lab.worker.evaluate.calibrated_margin=checked
    return repeat,lab,agent,job,data


def collect(bank,case,seed,name):
    import torch
    repeat,lab,agent,job,data=setup(bank,case,seed,name)
    need_votes=name!=PLAIN and name.split("_")[0] not in SINGLE
    if need_votes:
        location=(LIB/"prototype_maxherding_20261211"/bank if bank=="imagenet50"
                  else LIB/"prototype_transfer_20261211/confirmation"/bank)/"geometry"
        filename=LIB/"npc_region_agreement_20261212"/bank/"neighbors.npy"
        assert lab.transfer.sha(filename)==NEAR[bank]
        assert lab.transfer.sha(location/"local_train.npy")==lab.transfer.read(location/"manifest.json")["files"]["local_train.npy"]
        near=np.load(filename)
        local=np.load(location/"local_train.npy",mmap_mode="r")
        assert near.shape==(len(local),13) and len(local)==len(job.eligible)
        predict=lab.transfer.original(False)["predict"]

    idx=np.empty(0,dtype=np.int64)
    y=idx.copy()
    remain=np.arange(len(job.eligible))
    rng=np.random.RandomState(seed)
    check=np.random.RandomState(seed)
    all_records=[]
    for b in GRID:
        path=data/f"{b:04d}.npz"
        desc=data/f"{b:04d}.json"
        expected=check.permutation(remain)[:job.count(len(idx),100,35000)]
        if path.exists() and desc.exists():
            with np.load(path) as r:
                q,can=r["q"],r["can"]
                np.testing.assert_array_equal(idx,r["previous"])
                np.testing.assert_array_equal(can,rng.permutation(remain)[:len(can)])
            record=json.loads(desc.read_text())
        else:
            if name==PLAIN or not len(idx):
                lab.changed_selector=lambda base,method,trace:base
            else:
                votes=predict(local,local,idx,y)[near] if need_votes else None
                def change(base,method,trace):
                    assert method==name
                    return hook(base,idx,votes,name.split("_")[0],trace)
                lab.changed_selector=change
            q,can,record=job.round(name,rng,idx,y,remain)
            assert not record["archived_classifier"]
            record.update(seed=seed,selector=name,annotation=agent.pin,budget=b)
            lab.worker.study.save_npz(path,previous=idx,q=q,can=can)
            lab.journal(desc,record)
        assert record["seed"]==seed and record["selector"]==name and record["annotation"]==agent.pin
        assert len(q)==len(np.unique(q))==100 and np.isin(q,can).all()
        np.testing.assert_array_equal(can,expected)
        assert record["candidate_sha256"]==lab.sha(can)
        if b==100:assert not np.array_equal(q,job.archive[:100])
        if b>100:
            assert (record["native_margin_sha256"]==record["effective_weight_sha256"])==(name==PLAIN)
            if name!=PLAIN:assert not record["fallback"] and record["formula"]==name.split("_")[0]
        labels=job.oracle.query(job.eligible[q])
        np.testing.assert_array_equal(labels,agent.obs[q])
        idx=np.r_[idx,q]
        y=np.r_[y,labels]
        remain=np.setdiff1d(remain,q)
        all_records.append(record)
        torch.cuda.empty_cache()
        print(bank,case,seed,name,b,"fresh acquisition",flush=True)
    assert len(idx)==len(set(idx))==1400
    rows=job.eligible[idx]
    saved=[]
    for b,rec in zip(GRID,all_records):
        pred=agent.predict(rows[:b],y[:b],seed)
        key=repeat.original.membership(rows[:b],y[:b])
        saved.append(dict(bank=bank,condition=case,seed=seed,method=name,budget=b,annotation_sha256=agent.pin,
                          candidate_sha256=rec["candidate_sha256"],bandwidth=rec["bandwidth"],
                          temperature=rec["temperature"],probe=rec.get("probe_sha256",""),
                          native_margin=rec.get("native_margin_sha256",""),weight=rec.get("effective_weight_sha256",""),
                          membership_key=key,test_count=len(pred),mlp=float(100*np.mean(pred==agent.truth)),
                          prediction_sha256=digest(pred.astype("<i8")),device=torch.cuda.get_device_name()))
        repeat.original.write_csv(data/"current.csv",saved)
        print(bank,case,seed,name,b,"fresh released MLP",flush=True)


def run(i,group="releasecheck"):
    rows=[tuple(r.split()) for r in (HERE/(group+".txt")).read_text().splitlines()]
    if group=="releasecheck":assert rows==list(jobs())
    bank,case,seed,name=rows[i]
    if bank!="imagenet50":assert (bank,"cifar100n",seed,name) in rows
    collect(bank,case,int(seed),name)


if __name__=="__main__":
    if len(sys.argv)==1:
        for row in jobs():print(*row)
    else:run(int(sys.argv[1]))
