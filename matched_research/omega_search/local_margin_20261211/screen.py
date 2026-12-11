"""Frozen final-batch replay against archived ImageNet50 U-Herding histories."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import grid

ROOT = Path(__file__).resolve().parent
SOURCE = grid.ROOT
METHOD = "local_margin"
from weight_local_margin import nearest_five, uncertainty
CONDITIONS = ("clean", "sym20", "sym30", "sym40", "sym50")
BUDGETS = (200, 400, 800, 1400)
REFS = ("uherding", "maxherding", "probcover", "npc", "weighted_npc")
PIN = "9f9aadcc4bad3338be8570129f73fcd0f6488072c34f87fd5106ac47040d3be8"


def state(prefix):
    cache = SOURCE/"geometry/cache"
    continuation = grid.Continuation(cache)
    first = np.load(cache/"first.npy")
    np.testing.assert_array_equal(prefix[:len(first)],first)
    for i in prefix[len(first):]:
        continuation.add(i)
    return continuation


def prepare():
    kernel = np.load(SOURCE/"geometry/rbf.npy",mmap_mode="r")
    n=len(kernel)
    neighbor=nearest_five(kernel)
    # Independent full-sort comparison on fixed, evenly spaced eligible rows.
    for j in np.linspace(0,n-1,64,dtype=int):
        expected=np.argsort(-kernel[j],kind="stable")
        np.testing.assert_array_equal(neighbor[j],expected[expected!=j][:5])
    np.save(ROOT/"nearest5.npy",neighbor)
    grid.worker.write(ROOT/"neighbors.json",dict(rows=n,k=5,kernel_sha256=grid.digest(SOURCE/"geometry/rbf.npy"),
                                                 sha256=grid.digest(ROOT/"nearest5.npy")))


def margins(features, unit, prefix, labels, cfg, checkpoint):
    ev=grid.worker.evaluate
    original=ev.logits
    captured=[]
    assert (checkpoint/"training_summary.json").is_file() and (checkpoint/"best.pt").is_file()
    def record(model, inputs, *args, **kwargs):
        scores=original(model,inputs,*args,**kwargs)
        if len(inputs)==len(unit):
            captured.append(scores)
        return scores
    ev.logits=record
    try:
        v, aux=ev.calibrated_margin(features,unit,prefix,labels,cfg,checkpoint)
    finally:
        ev.logits=original
    assert len(captured)==1 and captured[0].shape==(len(unit),50)
    return captured[0],v,float(aux["temperature"])


def evaluate_one(root, c, b, method):
    # The native fitter's acquisition-length assertion is its only adaptation.
    source = Path(grid.__file__).read_bytes()
    assert hashlib.sha256(source).hexdigest() == PIN
    old = "assert len(rows) == 2000 or"
    assert source.decode().count(old) == 1
    ns = dict(grid.__dict__)
    exec(compile(source.decode().replace(old,f"assert len(rows) == {b} or"),grid.__file__,"exec"),ns)
    ns.update(ROOT=root, task=lambda i:(c,method), BUDGETS=(b,))
    ns["fit"](0)


def screen(i):
    c,b=CONDITIONS[i//len(BUDGETS)],BUDGETS[i%len(BUDGETS)]
    cell = ROOT/"cells"/c/f"{b:04d}"
    cell.mkdir(exist_ok=True,parents=True)
    eligible = np.load(SOURCE/"inputs/eligible.npy")
    truth_sha = json.loads((SOURCE/"inputs/annotation_hashes.json").read_text())[c]
    noise = SOURCE/"inputs"/f"{c}.npy"
    assert grid.digest(noise) == truth_sha
    oracle = grid.worker.AcquiredOracle(noise,eligible,truth_sha)
    with np.load(SOURCE/"orders"/c/"uherding.npz") as h:
        hist = h["local"][:b]
        np.testing.assert_array_equal(h["rows"][:b],eligible[hist])
        np.testing.assert_array_equal(h["known"][:b],np.load(noise)[eligible[hist]])
    prefix, baseline = hist[:-100], hist[-100:]
    known = oracle.query(eligible[prefix])
    with (SOURCE/"accuracy.csv").open() as f:
        refs = {r["method"]:r for r in csv.DictReader(f) if r["condition"]==c and int(r["budget"])==b and r["method"] in REFS}
    assert set(refs)==set(REFS)
    for r in refs.values():
        assert r["annotation_sha256"]==truth_sha and r["seed"]=="0"
    assert refs["uherding"]["membership_key"]==grid.worker.study.membership_key(eligible[hist],np.load(noise)[eligible[hist]])
    raw = np.asarray(grid.features("train")[eligible])
    unit = grid.worker.a.unit_features(raw)
    cfg=grid.config()
    assert cfg.RNG_SEED==0 and cfg.MODEL.NUM_CLASSES==50 and cfg.OPTIM.MAX_EPOCH==300
    checkpoint = SOURCE/"orders"/c/f"cal_{len(prefix):04d}"
    logits, v, tau = margins(raw,unit,prefix,known,cfg,checkpoint)
    del raw, unit
    control, _ = state(prefix).query(v)
    np.testing.assert_array_equal(control, baseline)
    neighbors=ROOT/"nearest5.npy"
    assert grid.digest(neighbors)==json.loads((ROOT/"neighbors.json").read_text())["sha256"]
    omega=uncertainty(logits,np.load(neighbors))
    chosen, _=state(prefix).query(omega)
    local=np.r_[prefix,chosen]
    labels=np.r_[known,oracle.query(eligible[chosen])]
    history=cell/"orders"/c/(METHOD+".npz")
    history.parent.mkdir(parents=True,exist_ok=True)
    grid.worker.study.save_npz(history,local=local,rows=eligible[local],known=labels)
    audit=dict(condition=c,budget=b,seed=0,test_count=2500,annotation_sha256=truth_sha,
               checkpoint_sha256=grid.digest(checkpoint/"best.pt"),temperature=tau,
               shared_prefix_key=grid.worker.study.membership_key(eligible[prefix],known),
               control_key=refs["uherding"]["membership_key"],query_replay="exact",
               shared_final_batch=len(np.intersect1d(chosen,baseline)),mean_weight=float(omega.mean()))
    grid.worker.write(cell/"replay.json",audit)
    evaluate_one(cell,c,b,METHOD)
    with (cell/"trajectories"/f"{c}_{METHOD}"/"accuracy.csv").open() as f:
        scored=list(csv.DictReader(f))
    assert len(scored)==1 and scored[0]["membership_key"]==grid.worker.study.membership_key(eligible[local],labels)
    assert int(scored[0]["test_count"])==2500
    mlp=float(scored[0]["mlp"])
    winner=max(REFS,key=lambda m:float(refs[m]["mlp"]))
    row=dict(**audit,candidate_key=scored[0]["membership_key"],candidate_mlp=mlp,
             u_mlp=float(refs["uherding"]["mlp"]),gain_vs_u=mlp-float(refs["uherding"]["mlp"]),
             candidate_1nn=float(scored[0]["one_nn"]),u_1nn=float(refs["uherding"]["one_nn"]),
             strongest_reference=winner,strongest_mlp=float(refs[winner]["mlp"]),gain_vs_best=mlp-float(refs[winner]["mlp"]))
    grid.worker.write(cell/"result.json",row)


def collect():
    rows=[json.loads((ROOT/"cells"/c/f"{b:04d}"/"result.json").read_text()) for c in CONDITIONS for b in BUDGETS]
    grid.base.write(ROOT/"paired.csv",rows)
    passed={}
    for c in CONDITIONS:
        subset=[r["gain_vs_u"] for r in rows if r["condition"]==c]
        passed[c]=bool(np.mean(subset)>=.5-1e-9 and np.count_nonzero(np.asarray(subset)>1.e-9)>=3)
    clean_best=np.mean([r["gain_vs_best"] for r in rows if r["condition"]=="clean"])
    symmetric_best=np.mean([r["gain_vs_best"] for r in rows if r["condition"]!="clean"])
    grid.worker.write(ROOT/"gate.json",dict(settings_passed=passed,
         clean_mean_vs_best=float(clean_best),symmetric_mean_vs_best=float(symmetric_best),
         advance=bool((passed["clean"] and clean_best>1.e-9) or
                      (sum(passed[c] for c in CONDITIONS[1:])>=3 and symmetric_best>1.e-9))))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("prepare","screen","collect"))
    parser.add_argument("index",type=int,nargs="?")
    a=parser.parse_args()
    screen(a.index) if a.stage=="screen" else globals()[a.stage]()
