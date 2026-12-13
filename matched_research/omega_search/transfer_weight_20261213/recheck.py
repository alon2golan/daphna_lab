"""Refit both parents and both target weights in one process for each seed."""
import csv
import hashlib
import sys

import numpy as np

from tasks import HERE, BANKS, CASES, GRID

P = HERE.parent
PRIOR = P/"classifier_seeds_20261212"
BUDGETS = (100,300,700,1100)
METHODS = ("maxherding","probcover","uherding","cross_max","cross_pc","rawjoint_max","rawjoint_pc")


def jobs():
    for case in CASES:
        for seed in range(3):
            for bank in BANKS:
                if case == "cifar100n" and bank == "imagenet50":
                    continue
                yield bank,case,seed


def run(i):
    import torch
    for name,digest in (("repeat","77016bfa6362a14ca747a3a120f521fb1aa199c25b5360761df6ab05e2284a19"),
                        ("canonical","113354562413c1f3f649ced302ede2d1cf43434b120dad8f04d1687234f61db0")):
        assert hashlib.sha256((PRIOR/f"{name}.py").read_bytes()).hexdigest()==digest
    sys.path.insert(0,str(PRIOR))
    import repeat
    from canonical import Canonical
    ev = repeat.original
    bank,case,seed = list(jobs())[i]
    assert (HERE/"recheck.txt").read_text().splitlines()[i].split() == [bank,case,str(seed)]
    root=HERE/"rechecks"/str(seed)
    repeat.ROOT=root
    path=root/bank/case
    agent=(repeat.Replay if bank=="imagenet50" else Canonical)(bank,case)
    assert path in agent.base.parents or path == agent.base
    with (HERE/"archive_native.csv").open() as f:
        old={(r["method"],int(r["budget"])):r["membership_key"] for r in csv.DictReader(f)
             if r["bank"]==bank and r["condition"]==case and r["seed"]=="0" and r["annotation_sha256"]==agent.pin}
    repeat.FOLDER.update({m:"co_coverage_20261212" for m in METHODS if m.startswith(("cross_","rawjoint_"))})
    orders={}
    for method in METHODS:
        if method in ("probcover","maxherding"):
            ids,rows=ev.geometry_order(bank,method,agent.eligible)
            y=agent.obs[ids]
        else:
            m="uherding_replay" if method=="uherding" else method
            rows,y,_=repeat.read(bank,case,m,agent.eligible,agent.obs,agent.pin)
        assert len(rows)==len(y)==len(set(rows))==1400
        if method in METHODS[:3]:
            for b in GRID:
                assert ev.membership(rows[:b],y[:b])==old[method,b]
        else:
            parent="probcover" if method.endswith("_pc") else "maxherding"
            np.testing.assert_array_equal(rows[:100],orders[parent][0][:100])
            with (P/"co_coverage_20261212"/bank/"nearest"/f"{case}_{method}.csv").open() as f:
                entries=list(csv.DictReader(f))
            assert len(entries)==14
            for b,r in zip(GRID,entries):
                assert int(r["budget"])==b and r["annotation_sha256"]==agent.pin
                assert r["membership_key"]==ev.membership(rows[:b],y[:b])
        orders[method]=rows,y
    records=[]
    for b in BUDGETS:
        preds = {}
        for method,(rows,y) in orders.items():
            result=agent.predict(rows[:b],y[:b],seed)
            preds[method]=result
            digest=hashlib.sha256(result.astype("<i8").tobytes()).hexdigest()
            score=float(100*np.mean(result==agent.truth))
            if b==100:
                parent="probcover" if method=="probcover" or method.endswith("_pc") else "maxherding"
                np.testing.assert_array_equal(result,preds[parent])
            records.append(dict(bank=bank,condition=case,acquisition_seed=0,eval_seed=seed,budget=b,
                                method=method,annotation_sha256=agent.pin,membership_key=ev.membership(rows[:b],y[:b]),
                                test_count=len(result),mlp=score,prediction_sha256=digest,device=torch.cuda.get_device_name()))
            ev.write_csv(path/"current.csv",records)
            print(bank,case,seed,b,method,score,flush=True)


if __name__ == "__main__":
    if len(sys.argv)==1:
        for item in jobs():
            print(*item)
    else:
        run(int(sys.argv[1]))
