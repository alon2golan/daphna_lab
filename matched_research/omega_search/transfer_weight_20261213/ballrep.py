"""Replicate the close ImageNet50 radii and the matched weights with new training seeds."""
import hashlib
import sys

import numpy as np

from otherball import Radius, SOURCE, geometry
from recheck import PRIOR
from reseed import seeded
from stress import link
from tasks import HERE,GRID

METHODS=("cross_pc","regret_pc","joint_pc")


def run(seed):
    import torch
    for path,digest in [(PRIOR/"repeat.py","77016bfa6362a14ca747a3a120f521fb1aa199c25b5360761df6ab05e2284a19"),
                        (HERE/"run_regret.py","d358687a72da5228b1361fb7837fd55c749fabda6c4d96ceb97c371b3ee7f8ab")]:
        assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
    sys.path.insert(0,str(PRIOR))
    import run_regret as core
    import repeat
    assert seed in (1,2)
    bank,case="imagenet50","clean"
    repeat.ROOT=HERE/"ballrep"/str(seed)
    agent=repeat.Replay(bank,case)
    out=agent.base
    core.ROOT=out/"scratch"
    core.native_posterior=seeded(core.native_posterior,seed)
    root=core.ROOT/bank
    link(HERE/bank/"evaluation_manifest.json",root/"evaluation_manifest.json")
    manifest=core.t.read(root/"evaluation_manifest.json")
    scan=core.t.read(SOURCE/bank/"order_audit.json")
    assert all(scan[k]==manifest[k] for k in ["feature_sha256","eligible_sha256"])
    orders={}
    for name in ("pc_r085","pc_r090"):
        with np.load(SOURCE/bank/"orders"/(name+".npz")) as h:
            ids,rows=h["local"],h["rows"]
        np.testing.assert_array_equal(agent.eligible[ids],rows)
        assert hashlib.sha256(rows.astype("<i8").tobytes()).hexdigest()==scan["arms"][name]["order_sha256"]
        orders[name]=rows,agent.obs[ids]
    # The unit orders do not change with the classifier RNG. Rebuild
    # the weighted orders using each arm's own history and training seed.
    for name in METHODS:
        policy=Radius(name)
        policy.ball_geometry=lambda eligible,nn:geometry(bank,"pc_r085",eligible)
        core.acquire(bank,case,name,policy)
        with np.load(root/"evaluation"/"orders"/case/(name+".npz")) as h:
            ids,rows,y=h["local"],h["rows"],h["known"]
        assert len(set(ids))==len(ids)==1400
        np.testing.assert_array_equal(agent.eligible[ids],rows)
        np.testing.assert_array_equal(agent.obs[ids],y)
        np.testing.assert_array_equal(orders["pc_r085"][0][:100],rows[:100])
        changes=0
        for b in GRID[1:]:
            rec=core.t.read(root/"rounds"/case/name/f"{b-100:04d}.json")
            assert rec["membership_key"]==core.membership(rows[:b],y[:b]) and rec["annotation_sha256"]==agent.pin
            if b==200:
                with np.load(root/"rounds"/case/name/"0100.npz") as h:
                    np.testing.assert_array_equal(agent.eligible[h["raw_same_history"]],orders["pc_r085"][0][100:200])
            changes+=int(rec["common_selections"]<100)
        assert changes>0
        orders[name]=rows,y
    saved=[]
    for b in GRID:
        predictions={}
        for name,(rows,y) in orders.items():
            pred=agent.predict(rows[:b],y[:b],seed)
            predictions[name]=pred
            if b==100 and name in METHODS:np.testing.assert_array_equal(pred,predictions["pc_r085"])
            saved.append(dict(bank=bank,condition=case,seed=seed,budget=b,method=name,
                         radius=.90 if name=="pc_r090" else .85,annotation_sha256=agent.pin,
                         membership_key=core.membership(rows[:b],y[:b]),test_count=len(pred),
                         mlp=float(100*np.mean(pred==agent.truth)),
                         prediction_sha256=hashlib.sha256(pred.astype("<i8").tobytes()).hexdigest(),
                         device=torch.cuda.get_device_name()))
        repeat.original.write_csv(out/"current.csv",saved)
        print(bank,case,seed,b,"verified two plain radii and three matched weights",flush=True)


if __name__=="__main__":
    if len(sys.argv)==1:
        print("imagenet50 clean 1\nimagenet50 clean 2")
    else:
        i=int(sys.argv[1])
        assert (HERE/"ballrep.txt").read_text().splitlines()[i]==f"imagenet50 clean {i+1}"
        run(i+1)
