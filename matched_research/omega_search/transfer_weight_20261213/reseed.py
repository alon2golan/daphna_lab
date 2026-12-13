"""Independent acquisition and readout seeds in both parents and full-pool classifier U."""
import csv
import hashlib
import sys

import numpy as np

from tasks import HERE,BANKS,CASES,GRID
from recheck import BUDGETS,PRIOR
from ambiguity import product

ARMS=("maxherding","probcover","uherding","cross_max","cross_pc")
SELECTORS={"uherding":"margin_max","cross_max":"cross_max","cross_pc":"cross_pc"}


def jobs():
    for case in CASES:
        for seed in (1,2):
            for bank in BANKS:
                if case=="cifar100n" and bank=="imagenet50":continue
                yield bank,case,seed


def seeded(original,seed):
    """Only substitute the training seed in the native acquisition head."""
    import torch
    def capture(evaluator):
        posterior=original(evaluator)
        def fit(raw,unit,ids,known,cfg,folder):
            assert cfg.RNG_SEED==0 and cfg.OPTIM.MAX_EPOCH==300
            other=cfg.clone()
            other.defrost()
            other.RNG_SEED=seed
            out=posterior(raw,unit,ids,known,other,folder)
            ck=torch.load(folder/"best.pt",map_location="cpu",weights_only=True)
            assert ck["trained_epochs"]==300 and ck["seed"]==seed
            assert cfg.RNG_SEED==0
            return out
        return fit
    return capture


class NativeMargin:
    needs_teacher=False

    def setup_max(self,state,nn):
        pass

    def score(self,p,margin,ids,arm):
        assert arm=="margin_max"
        np.testing.assert_allclose(product.binary.chance.uncertainty(p,"uherding"),margin,atol=1.e-6)
        return margin,dict(native_margin=True)


def run(i):
    import torch
    bank,case,seed=list(jobs())[i]
    assert (HERE/"reseed.txt").read_text().splitlines()[i].split()==[bank,case,str(seed)]
    for f,pin in [(HERE/"run_regret.py","d358687a72da5228b1361fb7837fd55c749fabda6c4d96ceb97c371b3ee7f8ab"),
                  (PRIOR/"repeat.py","77016bfa6362a14ca747a3a120f521fb1aa199c25b5360761df6ab05e2284a19"),
                  (PRIOR/"canonical.py","113354562413c1f3f649ced302ede2d1cf43434b120dad8f04d1687234f61db0")]:
        assert hashlib.sha256(f.read_bytes()).hexdigest()==pin
    product.check()
    import run_regret as core
    sys.path.insert(0,str(PRIOR))
    import repeat
    from canonical import Canonical
    root=HERE/"replicas"/str(seed)
    out=root/bank/case
    out.mkdir(exist_ok=True,parents=True)
    repeat.ROOT=root
    agent=(repeat.Replay if bank=="imagenet50" else Canonical)(bank,case)
    assert out in agent.base.parents or out==agent.base
    # Keep the acquisition scratch and all previous studies separate. The CSV
    # below is the only score source. Never import seed-zero cached MLP scores.
    core.ROOT=out/"scratch"
    core.native_posterior=seeded(core.native_posterior,seed)
    slot=core.ROOT/bank
    slot.mkdir(exist_ok=True,parents=True)
    manifest=slot/"evaluation_manifest.json"
    expected=HERE/bank/manifest.name
    if not manifest.exists():manifest.symlink_to(expected)
    assert manifest.resolve()==expected.resolve()
    with (HERE/"archive_native.csv").open() as f:
        original={(r["method"],int(r["budget"])):r["membership_key"] for r in csv.DictReader(f)
                  if r["bank"]==bank and r["condition"]==case and r["seed"]=="0" and r["annotation_sha256"]==agent.pin}
    orders={}
    for m in ARMS[:2]:
        ids,rows=repeat.original.geometry_order(bank,m,agent.eligible)
        y=agent.obs[ids]
        for b in GRID:assert core.membership(rows[:b],y[:b])==original[m,b]
        orders[m]=(rows,y)
    for m,arm in SELECTORS.items():
        idx=slot/"evaluation"/"orders"/case/(arm+".npz")
        if not idx.is_file():
            policy=NativeMargin() if m=="uherding" else product.Product(arm)
            core.acquire(bank,case,arm,policy)
        with np.load(idx) as h:
            ids,rows,y=h["local"],h["rows"],h["known"]
        assert len(set(ids))==len(rows)==1400
        np.testing.assert_array_equal(rows,agent.eligible[ids])
        np.testing.assert_array_equal(y,agent.obs[ids])
        for b in GRID[1:]:
            rec=core.t.read(slot/"rounds"/case/arm/f"{b-100:04d}.json")
            assert rec["membership_key"]==core.membership(rows[:b],y[:b])
            assert rec["annotation_sha256"]==agent.pin
            if m=="uherding":
                assert rec["common_selections"]==100 and rec["native_margin"]
        parent="probcover" if m=="cross_pc" else "maxherding"
        np.testing.assert_array_equal(orders[parent][0][:100],rows[:100])
        np.testing.assert_array_equal(orders[parent][1][:100],y[:100])
        orders[m]=(rows,y)
    records=[]
    for b in BUDGETS:
        preds={}
        for m in ARMS:
            rows,y=orders[m]
            pred=agent.predict(rows[:b],y[:b],seed)
            preds[m]=pred
            if b==100:
                parent="probcover" if m in ("probcover","cross_pc") else "maxherding"
                np.testing.assert_array_equal(preds[parent],pred)
            records.append(dict(bank=bank,condition=case,acquisition_seed=seed,eval_seed=seed,budget=b,
                                method=m,annotation_sha256=agent.pin,membership_key=core.membership(rows[:b],y[:b]),
                                test_count=len(pred),mlp=float(100*np.mean(pred==agent.truth)),
                                prediction_sha256=hashlib.sha256(pred.astype("<i8").tobytes()).hexdigest(),
                                device=torch.cuda.get_device_name()))
            repeat.original.write_csv(out/"current.csv",records)
            print(seed,bank,case,m,b,records[-1]["mlp"],flush=True)


if __name__=="__main__":
    if len(sys.argv)==1:
        import contextlib
        with contextlib.redirect_stdout(sys.stderr):product.check()
        for item in jobs():print(*item)
    else:run(int(sys.argv[1]))
