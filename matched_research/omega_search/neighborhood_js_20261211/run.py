"""Full own-history acquisitions using the archived U-Herding classifier and geometry."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import grid
from weight_neighborhood import weights

ROOT=Path(__file__).resolve().parent
SOURCE=grid.ROOT
C=("clean","sym20","sym30","sym40","sym50")
B=(100,400,800,1400)
REFS=("uherding","maxherding","probcover","npc")
ARM="neighborhood_js"
P=SOURCE.parent
CAL=P/"covherding_balanced_coverage_20261211/imagenet50"
PIN="9f9aadcc4bad3338be8570129f73fcd0f6488072c34f87fd5106ac47040d3be8"


def acquire(index):
    c=C[index]
    eligible=np.load(SOURCE/"inputs/eligible.npy")
    noise=SOURCE/"inputs"/f"{c}.npy"
    sha=json.loads((SOURCE/"inputs/annotation_hashes.json").read_text())[c]
    oracle=grid.worker.AcquiredOracle(noise,eligible,sha)
    path=P/"imagenet50_local_margin_20261211/nearest5.npy"
    assert grid.digest(path)=="a094790397a821837249240859e92d7857a20938c254d764a7615b5be5a98c23"
    near=np.load(path)
    primary=SOURCE/"geometry/cache"
    rows=np.load(primary/"first.npy")
    state=grid.Continuation(primary)
    with np.load(SOURCE/"orders"/c/"uherding.npz") as ref:
        np.testing.assert_array_equal(rows,ref["local"][:100])
        reference_query=ref["local"][100:200].copy()
        reference_obs=ref["known"][:100].copy()
    known=oracle.query(eligible[rows])
    np.testing.assert_array_equal(known,reference_obs)
    cfg=grid.config()
    assert cfg.RNG_SEED==0 and cfg.MODEL.NUM_CLASSES==50 and cfg.OPTIM.MAX_EPOCH==300
    raw=np.asarray(grid.features("train")[eligible])
    unit=grid.worker.a.unit_features(raw)
    dest=ROOT/"orders"/c
    dest.mkdir(parents=True,exist_ok=True)
    diagnostics=[]
    for target in range(200,1401,100):
        shared=target==200
        checkpoint=(SOURCE/"orders"/c if shared else dest)/f"cal_{len(rows):04d}"
        if shared:
            assert (checkpoint/"training_summary.json").is_file() and (checkpoint/"best.pt").is_file()
        captured=[]
        ev=grid.worker.evaluate
        native=ev.study.margin_weights
        def observe_probabilities(p):
            captured.append(p)
            return native(p)
        ev.study.margin_weights=observe_probabilities
        try:
            margin,aux=ev.calibrated_margin(raw,unit,rows,known,cfg,checkpoint)
        finally:
            ev.study.margin_weights=native
        assert len(captured)==1 and captured[0].shape==(len(eligible),50)
        if shared:
            baseline,_=grid.Continuation(primary).query(margin)
            np.testing.assert_array_equal(reference_query,baseline)
        omega=weights(captured[0],near)
        selected,_=state.query(omega)
        diagnostics.append(dict(pre_budget=len(rows),membership_key=grid.worker.study.membership_key(eligible[rows],known),
                                temperature=float(aux["temperature"]),checkpoint_sha256=grid.digest(checkpoint/"best.pt"),
                                mean_weight=float(omega.mean()),zero_targets=int((omega==0).sum())))
        rows=np.r_[rows,selected]
        known=np.r_[known,oracle.query(eligible[selected])]
        assert len(np.unique(rows))==target
        print(c,target,flush=True)
    np.testing.assert_array_equal(known,np.load(noise)[eligible[rows]])
    grid.worker.study.save_npz(dest/(ARM+".npz"),local=rows,rows=eligible[rows],known=known)
    grid.worker.write(dest/"audit.json",dict(shared_100=True,u_query_200="exact",annotation_sha256=sha,batches=diagnostics))


def run(index):
    acquire(index)
    raw=Path(grid.__file__).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==PIN
    check="assert len(rows) == 2000 or"
    assert raw.decode().count(check)==1
    scope=dict(grid.__dict__)
    exec(compile(raw.decode().replace(check,"assert len(rows) == 1400 or"),grid.__file__,"exec"),scope)
    scope.update(ROOT=ROOT,BUDGETS=B,task=lambda i:(C[i],ARM))
    scope["fit"](index)


def collect():
    with (SOURCE/"accuracy.csv").open() as f:
        refs={(r["condition"],r["method"],int(r["budget"])):r for r in csv.DictReader(f)}
    with (CAL/"accuracy.csv").open() as f:
        calibrated={(r["condition"],int(r["budget"])):r for r in csv.DictReader(f) if r["method"]=="pc_calibrated"}
    output=[]
    passed={}
    for c in C:
        with (ROOT/"trajectories"/f"{c}_{ARM}"/"accuracy.csv").open() as f:
            rows=list(csv.DictReader(f))
        assert [int(r["budget"]) for r in rows]==list(B)
        with np.load(ROOT/"orders"/c/(ARM+".npz")) as o:
            hist,labels=o["rows"],o["known"]
        gain=[]
        for r,b in zip(rows,B):
            pc=calibrated[c,b]
            fixed=refs[c,"probcover",b]
            assert pc["membership_key"]==fixed["membership_key"] and pc["annotation_sha256"]==fixed["annotation_sha256"]
            assert float(pc["mlp"])==float(fixed["mlp"]) and float(pc["one_nn"])==float(fixed["one_nn"])
            assert r["membership_key"]==grid.worker.study.membership_key(hist[:b],labels[:b])
            assert r["seed"]=="0" and int(r["test_count"])==2500
            best=max(REFS,key=lambda m:float(refs[c,m,b]["mlp"]))
            row=dict(**r,best_mlp_reference=best)
            for m in REFS:
                ref=refs[c,m,b]
                assert r["annotation_sha256"]==ref["annotation_sha256"] and ref["seed"]=="0"
                row[m+"_mlp"]=float(ref["mlp"])
                row[m+"_one_nn"]=float(ref["one_nn"])
            if b==100:
                assert r["membership_key"]==refs[c,"uherding",b]["membership_key"]
                assert float(r["mlp"])==row["uherding_mlp"] and float(r["one_nn"])==row["uherding_one_nn"]
            d=float(r["mlp"])-row[best+"_mlp"]
            row["gain_vs_best"]=d
            gain.append(d)
            output.append(row)
        passed[c]=bool(np.mean(gain)>=.5-1.e-9 and sum(x>1.e-9 for x in gain)>=3)
    grid.base.write(ROOT/"paired.csv",output)
    grid.worker.write(ROOT/"gate.json",dict(passes=passed,advance=passed["clean"] or sum(passed[c] for c in C[1:])>=3))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("run","collect"))
    parser.add_argument("index",type=int,nargs="?")
    args=parser.parse_args()
    run(args.index) if args.stage=="run" else collect()
