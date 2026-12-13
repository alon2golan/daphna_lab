"""Complete the existing renewed MaxHerding shared-regret trajectories."""
import csv
import hashlib
import sys
import numpy as np

from tasks import HERE,GRID
from reseed import jobs,PRIOR,BUDGETS
from symmetric import HUMAN


def run(i):
    bank,case,seed=list(jobs())[i]
    assert (HERE/"maxrepeat.txt").read_text().splitlines()[i].split()==[bank,case,str(seed)]
    assert seed in (1,2)
    assert bank=="imagenet50" or (bank,"cifar100n",seed) in set(jobs())
    for f,pin in [(HERE/"run_regret.py","d358687a72da5228b1361fb7837fd55c749fabda6c4d96ceb97c371b3ee7f8ab"),
                  (PRIOR/"repeat.py","77016bfa6362a14ca747a3a120f521fb1aa199c25b5360761df6ab05e2284a19"),
                  (PRIOR/"canonical.py","113354562413c1f3f649ced302ede2d1cf43434b120dad8f04d1687234f61db0")]:
        assert hashlib.sha256(f.read_bytes()).hexdigest()==pin
    import torch
    import run_regret as core
    sys.path.insert(0,str(PRIOR))
    import repeat
    from canonical import Canonical
    root=HERE/"maxrepeat"/str(seed)
    data=root/bank/case
    data.mkdir(exist_ok=True,parents=True)
    repeat.ROOT=root/"eval"
    agent=(repeat.Replay if bank=="imagenet50" else Canonical)(bank,case)
    if case=="cifar100n":assert agent.pin==HUMAN
    src=HERE/"replicas"/str(seed)/bank/case
    archive=src/"scratch"/bank
    with np.load(archive/"evaluation/orders"/case/"cross_max.npz") as q:
        ids,rows,y=q["local"],q["rows"],q["known"]
    assert len(set(ids))==len(ids)==1400
    np.testing.assert_array_equal(rows,agent.eligible[ids])
    np.testing.assert_array_equal(y,agent.obs[ids])
    with (src/"current.csv").open() as f:
        saved={int(r["budget"]):r for r in csv.DictReader(f) if r["method"]=="cross_max"}
    assert tuple(sorted(saved))==tuple(BUDGETS)
    with (HERE/"geometry"/str(seed)/bank/case/"current.csv").open() as f:
        controls={int(r["budget"]):r for r in csv.DictReader(f) if r["method"]=="maxherding"}
    assert tuple(sorted(controls))==GRID
    out=[]
    for b in GRID:
        key=core.membership(rows[:b],y[:b])
        ctrl=controls[b]
        assert int(ctrl["seed"])==seed and ctrl["annotation_sha256"]==agent.pin
        assert (ctrl["membership_key"]==key)==(b==100)
        if b!=100:
            desc=core.t.read(archive/"rounds"/case/"cross_max"/f"{b-100:04d}.json")
            assert desc["membership_key"]==key and desc["annotation_sha256"]==agent.pin
        if b in saved:
            rec=saved[b]
            assert int(rec["acquisition_seed"])==int(rec["eval_seed"])==seed
            assert rec["membership_key"]==key and rec["annotation_sha256"]==agent.pin
            mlp=float(rec["mlp"])
            prediction=rec["prediction_sha256"]
            if b==100:assert prediction==ctrl["prediction_sha256"] and mlp==float(ctrl["mlp"])
            device=rec["device"]
        else:
            pred=agent.predict(rows[:b],y[:b],seed)
            mlp=float(100*np.mean(pred==agent.truth))
            prediction=hashlib.sha256(pred.astype("<i8").tobytes()).hexdigest()
            device=torch.cuda.get_device_name()
        out.append(dict(bank=bank,condition=case,seed=seed,method="cross_max",budget=b,
                        annotation_sha256=agent.pin,membership_key=key,test_count=len(agent.truth),
                        mlp=mlp,prediction_sha256=prediction,device=device,previous=b in saved))
        repeat.original.write_csv(data/"current.csv",out)
        print(bank,case,seed,b,"paired MaxHerding repeat",flush=True)


if __name__=="__main__":
    if len(sys.argv)==1:
        for row in jobs():print(*row)
    else:run(int(sys.argv[1]))
