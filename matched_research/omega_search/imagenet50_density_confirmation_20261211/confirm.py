"""Matched 100-400-label test of ImageNet50 density votes on fresh annotation draws."""
import argparse
import csv
import hashlib
import inspect
import io
import json
from pathlib import Path

import numpy as np
import grid


ROOT = Path(__file__).resolve().parent
SOURCE = grid.ROOT
BANK = grid.BANK
DENSITY = SOURCE.parent/"imagenet50_density_vote_20261211"
CALIBRATED = SOURCE.parent/"covherding_balanced_coverage_20261211/imagenet50/evaluation"
PIN = "9f9aadcc4bad3338be8570129f73fcd0f6488072c34f87fd5106ac47040d3be8"
FINGERPRINTS = {
    "test_features.npy":"070d0456aa456116f1f1c69b512cff601c4d36944413e07e4c9ab20596deb71a",
    "test_targets.npy":"7291cc990ba152213b76dcf8ea18406b3e88497afc3a9778627b0fd4f4a03dcb",
    "train_features.npy":"a1721271472ba9b2731bf2261a2f10f4e6ee6ad089adc34402317bbac0c642ab",
    "train_targets.npy":"0f84d22ef9392ca8bd1f1a85d2c08e2ec28d43352699912861fa9379016f0f36",
}
DRAWS = (2026121101,2026121102)
CASES = ("sym20","sym30")
BUDGETS = (100,200,300,400)
CANDIDATE = "density_vote"
FIXED = (CANDIDATE,"maxherding","probcover")
U = "uherding"


def fingerprint(y):
    out=io.BytesIO()
    np.save(out,y,allow_pickle=False)
    return hashlib.sha256(out.getvalue()).hexdigest()


def generator(truth,seed):
    rng=np.random.default_rng(seed)
    first=rng.permutation(len(truth))
    positions=rng.permutation(len(truth))
    replacement=(truth+rng.integers(1,50,len(truth)))%50
    observed={}
    for c in CASES:
        n=round(len(truth)*int(c[-2:])/100)
        y=truth.copy()
        y[positions[:n]]=replacement[positions[:n]]
        assert np.sum(y!=truth)==n and y.min()>=0 and y.max()<50
        observed[c]=y
    return first,observed


def prefix(folder,c,m):
    with np.load(folder/"orders"/c/(m+".npz")) as a:
        return a["local"][:400],a["rows"][:400],a["known"][:400]


def preflight():
    source=SOURCE/"inputs"
    assert grid.digest(Path(grid.__file__))==PIN
    assert json.loads((source/"bank_hashes.json").read_text())==FINGERPRINTS
    for name,expected in FINGERPRINTS.items():
        assert grid.digest(BANK/name)==expected
    truth=np.load(BANK/"train_targets.npy")
    test=np.load(BANK/"test_targets.npy")
    assert test.shape==(2500,) and np.array_equal(np.bincount(test),np.full(50,50))
    eligible=np.load(source/"eligible.npy")
    first,old=generator(truth,0)
    cut=len(truth)//10
    np.testing.assert_array_equal(np.sort(first[:cut]),np.load(source/"validation.npy"))
    np.testing.assert_array_equal(np.sort(first[cut:]),eligible)
    old_hash=json.loads((source/"annotation_hashes.json").read_text())
    for c in CASES:
        np.testing.assert_array_equal(old[c],np.load(source/(c+".npy")))
        assert fingerprint(old[c])==old_hash[c]
    hashes=[]
    expected_orders={}
    for m in FIXED:
        source_method=DENSITY if m==CANDIDATE else SOURCE
        ix,rows,known=prefix(source_method,"clean",m)
        assert len(ix)==len(np.unique(ix))==400
        np.testing.assert_array_equal(eligible[ix],rows)
        np.testing.assert_array_equal(truth[rows],known)
        for c in CASES:
            ci,cr,ck=prefix(source_method,c,m)
            np.testing.assert_array_equal(ci,ix)
            np.testing.assert_array_equal(cr,rows)
            np.testing.assert_array_equal(ck,old[c][rows])
        if m=="probcover":
            ci,cr,ck=prefix(CALIBRATED,"clean","pc_calibrated")
            np.testing.assert_array_equal(ci,ix)
            np.testing.assert_array_equal(cr,rows)
            np.testing.assert_array_equal(ck,known)
        expected_orders[m]=(ix,rows)
    for draw in DRAWS:
        _,noise=generator(truth,draw)
        dest=ROOT/str(draw)
        inputs=dest/"inputs"
        inputs.mkdir(parents=True,exist_ok=True)
        for name in ("eligible.npy","validation.npy"):
            path=inputs/name
            if not path.exists(): path.symlink_to(source/name)
            assert grid.digest(path)==grid.digest(source/name)
        current={}
        for c,y in noise.items():
            path=inputs/(c+".npy")
            if not path.exists(): np.save(path,y)
            current[c]=grid.digest(path)
            assert current[c]==fingerprint(y) and current[c]!=old_hash[c]
            hashes.append(current[c])
            for m,(ix,rows) in expected_orders.items():
                folder=dest/"orders"/c
                folder.mkdir(parents=True,exist_ok=True)
                actual=grid.worker.AcquiredOracle(path,eligible,current[c]).query(rows)
                grid.worker.study.save_npz(folder/(m+".npz"),local=ix,rows=rows,known=actual)
        assert np.all((noise["sym20"]==truth)|(noise["sym20"]==noise["sym30"]))
        grid.worker.write(inputs/"annotation_hashes.json",current)
    assert len(set(hashes))==4
    grid.worker.write(ROOT/"manifest.json",dict(source=PIN,bank=FINGERPRINTS,draws=DRAWS,budgets=BUDGETS,
                    counts={c:int((old[c]!=truth).sum()) for c in CASES},eligible=len(eligible),
                    validation=cut,clean_test=len(test),orders={m:fingerprint(x[1]) for m,x in expected_orders.items()},
                    annotations={str(d):json.loads((ROOT/str(d)/"inputs/annotation_hashes.json").read_text()) for d in DRAWS}))
    print("Seed-zero, clean bank/split, annotated geometry histories and calibrated ProbCover equality passed",flush=True)


def short_function(fn,namespace):
    source=inspect.getsource(fn)
    if fn is grid.fit:
        old,new="assert len(rows) == 2000 or","assert len(rows) == 400 or"
    else:
        old,new="assert len(rows) == len(np.unique(rows)) == 2000","assert len(rows) == len(np.unique(rows)) == 400"
    if grid.digest(Path(grid.__file__))!=PIN or source.count(old)!=1:
        raise ValueError("Changed frozen native selector or classifier")
    compiled={}
    exec(compile(source.replace(old,new),grid.__file__,"exec"),namespace,compiled)
    return compiled[fn.__name__]


def tasks(stage):
    return [(d,c,m) for d in DRAWS for c in CASES for m in (FIXED if stage==1 else (U,))]


def fit(stage,index):
    if stage==2 and not json.loads((ROOT/"decision_stage1.json").read_text())["passes"]:
        raise ValueError("Stage 2 is permitted only after the prespecified geometry gate")
    draw,c,m=tasks(stage)[index]
    dest=ROOT/str(draw)
    inputs=dest/"inputs"
    state=dict(grid.__dict__,ROOT=dest,INPUT=inputs,BUDGETS=BUDGETS,task=lambda _: (c,m))
    if stage==2:
        short_function(grid.select,state)(0)
        ui,ur,uy=prefix(dest,c,U)
        mi,mr,my=prefix(dest,c,"maxherding")
        np.testing.assert_array_equal(ui[:100],mi[:100])
        np.testing.assert_array_equal(ur[:100],mr[:100])
        np.testing.assert_array_equal(uy[:100],my[:100])
    short_function(grid.fit,state)(0)


def read_csv(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def export(stage):
    manifest=json.loads((ROOT/"manifest.json").read_text())
    assert manifest["source"]==PIN and manifest["bank"]==FINGERPRINTS and grid.digest(BANK/"test_targets.npy")==FINGERPRINTS["test_targets.npy"]
    required=tasks(1)+(tasks(2) if stage==2 else [])
    result=[]; by={}
    clean=np.load(BANK/"train_targets.npy")
    for d,c,m in required:
        root=ROOT/str(d)
        records=read_csv(root/"trajectories"/f"{c}_{m}"/"accuracy.csv")
        assert [int(r["budget"]) for r in records]==list(BUDGETS)
        ix,rows,known=prefix(root,c,m)
        np.testing.assert_array_equal(np.load(root/"inputs/eligible.npy")[ix],rows)
        observed=root/"inputs"/(c+".npy")
        sha=grid.digest(observed)
        assert manifest["annotations"][str(d)][c]==sha
        np.testing.assert_array_equal(np.load(observed)[rows],known)
        for r,b in zip(records,BUDGETS):
            assert (r["method"],r["condition"],int(r["seed"]),r["annotation_sha256"],int(r["test_count"]))==(m,c,0,sha,2500)
            assert grid.worker.study.membership_key(rows[:b],known[:b])==r["membership_key"]
            result.append(dict(r,noise_draw=d,corrupted_purchases=int(np.sum(known[:b]!=clean[rows[:b]]))))
            by[d,c,m,b]=float(r["mlp"])
    output=[]; summary=[]
    references=("maxherding","probcover")+((U,) if stage==2 else ())
    for d in DRAWS:
        for c in CASES:
            deltas=[]
            for b in BUDGETS:
                values={m:by[d,c,m,b] for m in references}
                candidate=by[d,c,CANDIDATE,b]
                delta=round(candidate-max(values.values()),6)
                output.append(dict(noise_draw=d,condition=c,budget=b,density_vote=candidate,**values,delta_pp=delta))
                deltas.append(delta)
            mean=float(np.mean(deltas)); wins=sum(x>0 for x in deltas)
            summary.append(dict(noise_draw=d,condition=c,wins=wins,budgets=len(deltas),mean_pp=mean,passes=wins>=3 and mean>=.5-1e-10))
    grid.base.write(ROOT/f"accuracy_stage{stage}.csv",result)
    grid.base.write(ROOT/f"paired_stage{stage}.csv",output)
    grid.base.write(ROOT/f"summary_stage{stage}.csv",summary)
    decision=dict(stage=stage,passes=all(r["passes"] for r in summary),cells=len(result))
    grid.worker.write(ROOT/f"decision_stage{stage}.json",decision)
    print(decision,summary,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["preflight","fit","export"])
    parser.add_argument("stage",type=int,choices=[1,2],nargs="?")
    parser.add_argument("index",type=int,nargs="?")
    a=parser.parse_args()
    if a.action=="preflight": preflight()
    elif a.action=="fit": fit(a.stage,a.index)
    else: export(a.stage)
