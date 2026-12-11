"""Draw-level replication with immutable Barlow features and native training."""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import study_transfer as native
from deep_al.vast_noisy.noise import generate_noise

P = native.native.PROJECTS
ROOT = P/"cifar100_barlow_symmetric_confirmation_20261211"
ARCHIVE = P/"cifar100_covsplit_20261208/barlow"
CALIB = P/"covherding_balanced_coverage_20261211/barlow"
PILOT = (100,400,800,1400)
RATES = ("sym20","sym30","sym40","sym50")
ANCHORS = ("clean","cifar100n")
METHODS = ("maxherding","probcover","uherding","inner_bootstrap_support","outer_bootstrap_support","pc_calibrated")
TASKS = [(c,m) for c in RATES+ANCHORS for m in METHODS]
CANDIDATES = METHODS[3:5]


def read(path):
    return json.loads(path.read_text())


def link(src, dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists():
        dest.symlink_to(src.resolve())
    if dest.resolve()!=src.resolve():
        raise ValueError(f"Unexpected attachment {dest}")


def prepare():
    original = native.worker.checked_plan(ARCHIVE)
    assert (original["seed"],original["epochs"],original["eligible_count"],original["test_count"]) == (0,300,45000,10000)
    prov = read(ARCHIVE/"inputs/provenance.json")
    files = prov["files"]
    proof = read(ARCHIVE/"geometry/identity.json")
    assert all(native.digest(Path(files[k])) == h for k,h in prov["sha256"].items())
    assert proof["eligible_sha"] == native.digest(ARCHIVE/"inputs/eligible.npy")
    assert proof["feature_sha"] == prov["sha256"]["train.features"]
    assert proof["test_sha"] == prov["sha256"]["test.features"]
    clean = np.load(files["train.labels"])
    np.testing.assert_array_equal(clean,np.load(native.native.HUMAN/"clean.npy"))
    assert original["noises"]["cifar100n"]["observed_sha256"] == native.native.HUMAN_HASH
    assert native.digest(Path(original["noises"]["cifar100n"]["observed_path"])) == native.native.HUMAN_HASH
    data = SimpleNamespace(train_labels=clean,classes=100,dataset="cifar100")
    seen = {c: set() for c in RATES}
    manifest = []
    for draw in (1,2):
        root = ROOT/f"draw_{draw}"
        root.mkdir(exist_ok=True)
        for name in ("inputs","geometry","manifest.json"):
            link(ARCHIVE/name,root/name)
        noises = {c:original["noises"][c] for c in ANCHORS}
        for c in RATES:
            old = original["noises"][c]
            rate = old["requested_rate"]
            y0,t0,_,_ = generate_noise(data,"sym",rate,0)
            np.testing.assert_array_equal(y0,np.load(old["observed_path"]))
            observed,transition,info,_ = generate_noise(data,"sym",rate,draw)
            np.testing.assert_array_equal(transition,t0)
            flips = int(np.count_nonzero(observed!=clean))
            assert info["source"] == "legacy_exact_symmetric_flips" and flips == info["noisy_count"] == round(len(clean)*rate)
            path = root/f"{c}_observed.npy"
            if path.exists():
                np.testing.assert_array_equal(np.load(path),observed)
            else:
                np.save(path,observed)
            sha = native.digest(path)
            assert sha != old["observed_sha256"] and sha not in seen[c]
            seen[c].add(sha)
            bundle = root/f"{c}.npz"
            np.savez(bundle,observed=observed,transition=transition,metadata=np.array(json.dumps(info)))
            noises[c] = dict(info,path=str(bundle),sha256=native.digest(bundle),observed_path=str(path),observed_sha256=sha)
            manifest.append(dict(draw=draw,condition=c,flips=flips,annotation_sha256=sha))
        tasks = [dict(id=f"{c}_{m}",condition=c,method=m,noise_type=noises[c]["type"],noise_rate=noises[c]["requested_rate"]) for c,m in TASKS]
        native.worker.write(root/"plan.json",dict(original,noises=noises,methods=list(METHODS),tasks=tasks,budgets=list(PILOT),
                            requested_evaluations=len(tasks)*len(PILOT),annotation_draw=draw))
        native.worker.checked_plan(root)
        for m in METHODS[:2]:
            link(ARCHIVE/"orders/geometry"/(m+".npz"),root/"orders/geometry"/(m+".npz"))
    native.worker.write(ROOT/"annotations.json",manifest)
    print("Verified eight distinct fresh symmetric annotations and all four seed-zero references",flush=True)


def select(draw,index):
    c,m = TASKS[index]
    assert c in RATES and m in METHODS[2:5]
    # Use the archived acquisition implementation including the original first 100
    # and native 2,000-step history. Only the four pilot prefixes are scored.
    if m=="uherding":
        native.select(native.native.CONDITIONS.index(c),margin=True)
    else:
        native.CPU = [(c,m)]
        native.select(0)


def calibrated():
    eligible=np.load(ARCHIVE/"inputs/eligible.npy")
    np.testing.assert_array_equal(eligible,np.load(CALIB/"eligible.npy"))
    with np.load(CALIB/"orders/pc_calibrated.npz") as h:
        local, rows = h["local"], h["rows"]
    assert local.dtype.kind in "iu" and len(np.unique(local)) == len(local) == 1400
    assert local.min() >= 0 and local.max() < len(eligible)
    np.testing.assert_array_equal(rows,eligible[local])
    meta=read(CALIB/"geometry.json")
    with np.load(ARCHIVE/"orders/geometry/probcover.npz") as fixed:
        same=np.array_equal(local,fixed["local"][:len(local)])
    if meta["delta"] == .65:
        assert same, "Calibrated .65 disagrees with original .65 release"
    native.worker.write(ROOT/"calibrated_identity.json",dict(radius=meta["delta"],same_as_fixed=bool(same)))
    dest=ROOT/"calibrated_order.npz"
    native.worker.study.save_npz(dest,local=local,rows=rows,known=np.empty(0,int))
    for draw in (1,2):
        link(dest,ROOT/f"draw_{draw}/orders/geometry/pc_calibrated.npz")


def collect(include_cal):
    rows=[]
    for draw in (1,2):
        root=ROOT/f"draw_{draw}"
        plan=native.worker.checked_plan(root)
        eligible=np.load(root/"inputs/eligible.npy")
        for c,m in TASKS:
            if (m=="pc_calibrated" and not include_cal) or (c in ANCHORS and draw==2):
                continue
            loc=ARCHIVE if c in ANCHORS and m!="pc_calibrated" else root
            hdir="geometry" if m in native.BLIND else c
            with np.load(loc/"orders"/hdir/(m+".npz")) as order:
                ids=order["rows"]
                np.testing.assert_array_equal(eligible[order["local"]],ids)
            noise=plan["noises"][c]
            labels=native.worker.AcquiredOracle(noise["observed_path"],eligible,noise["observed_sha256"]).query(ids)
            with (loc/"trajectories"/f"{c}_{m}"/"accuracy.csv").open() as f:
                rr=[r for r in csv.DictReader(f) if int(r["budget"]) in PILOT]
            assert [int(r["budget"]) for r in rr]==list(PILOT)
            for r in rr:
                b=int(r["budget"])
                assert (r["method"],r["condition"],r["annotation_sha256"],r["seed"])==(m,c,noise["observed_sha256"],"0")
                assert r["membership_key"]==native.worker.study.membership_key(ids[:b],labels[:b])
                rows.append(dict(r,noise_draw=draw if c in RATES else "fixed"))
    native.write(ROOT/("accuracy.csv" if include_cal else "primary_accuracy.csv"),rows)
    paired=[]
    gate=[]
    references=METHODS[:3]+(("pc_calibrated",) if include_cal else ())
    table={(r["noise_draw"],r["condition"],int(r["budget"]),r["method"]):r for r in rows}
    for draw,c in sorted({(r["noise_draw"],r["condition"]) for r in rows},key=str):
        for candidate in (*CANDIDATES, "both"):
            members=CANDIDATES if candidate=="both" else (candidate,)
            selection=[]
            for b in PILOT:
                series={m:table[draw,c,b,m] for m in members+references}
                assert len({r["annotation_sha256"] for r in series.values()})==1
                pair=dict(noise_draw=draw,condition=c,budget=b,candidate=candidate)
                for metric in ("mlp","one_nn"):
                    worst=min(float(series[m][metric]) for m in members)
                    best=max(float(series[m][metric]) for m in references)
                    pair[metric+"_gain_vs_best"]=round(worst-best,6)
                    for ref in references:
                        pair[metric+"_gain_vs_"+ref]=round(worst-float(series[ref][metric]),6)
                selection.append(pair["mlp_gain_vs_best"])
                paired.append(pair)
            wins=sum(g>0 for g in selection)
            mean=float(np.mean(selection))
            gate.append(dict(noise_draw=draw,condition=c,candidate=candidate,wins=wins,mean_mlp_gain=mean,
                             passes=bool(wins>=3 and mean>=.5) if include_cal else "pending fourth reference"))
    prefix="" if include_cal else "primary_"
    native.write(ROOT/(prefix+"paired.csv"),paired)
    native.write(ROOT/(prefix+"gate.csv"),gate)
    print(len(rows),"audited pilot cells",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices=("prepare","select","calibrated","fit","collect","collect4"))
    cli.add_argument("draw",nargs="?",type=int,default=1)
    cli.add_argument("index",nargs="?",type=int)
    args=cli.parse_args()
    native.ROOT=ROOT/f"draw_{args.draw}"
    native.BLIND=("maxherding","probcover","pc_calibrated")
    native.INDEPENDENT_START=("probcover","pc_calibrated")
    native.BANK=Path(read(ARCHIVE/"inputs/provenance.json")["files"]["test.labels"]).parent
    if args.stage=="prepare": prepare()
    elif args.stage=="select": select(args.draw,args.index)
    elif args.stage=="calibrated": calibrated()
    elif args.stage=="fit":
        c,m = TASKS[args.index]
        native.SCREEN=PILOT
        if m=="pc_calibrated" and read(ROOT/"calibrated_identity.json")["same_as_fixed"]:
            loc=ARCHIVE if c in ANCHORS else native.ROOT
            old=loc/"trajectories"/f"{c}_probcover"/"accuracy.csv"
            with old.open() as f:
                rows=[dict(r,method=m) for r in csv.DictReader(f) if int(r["budget"]) in PILOT]
            assert len(rows)==len(PILOT)
            folder=native.ROOT/"trajectories"/f"{c}_{m}"
            folder.mkdir(parents=True,exist_ok=True)
            native.write(folder/"accuracy.csv",rows)
        else:
            native.evaluate(args.index,"screen")
    else: collect(args.stage=="collect4")
