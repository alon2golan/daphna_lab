"""Resample test images once for the whole curve, preserving every within-image pairing."""
import csv
import json
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
LIB=ROOT.parent
BASE=LIB/"graph_variance_weight_20261211"
sys.path.insert(0,str(LIB/"shared_replacements_20261212/original"))
from clean_intervals import boot, intervals, REPEATS, SEED, predict

FOLDERS={"chance_margin":LIB/"chance_margin_20261212","pair_margin":LIB/"chance_margin_20261212",
         "regret_pc":LIB/"prototype_regret_20261212","total_pc":LIB/"prototype_regret_20261212",
         "joint_pc":ROOT,"paired_margin":ROOT,"released_chance":ROOT,"chance_pc":ROOT,
         "shared_pc":LIB/"shared_replacements_20261212/original"}
PAIRS={"byol":{"regret_pc":["probcover","total_pc"]},
       "simclr":{"joint_pc":["probcover","chance_pc","shared_pc"]},
       "imagenet50":{"chance_margin":["uherding","pair_margin","paired_margin"],"released_chance":["paired_margin"]}}


def read(bank,case,method,pin):
    src=FOLDERS.get(method,BASE)
    f=BASE/"archive_native.csv" if src==BASE else src/bank/"native"/f"{case}_{method}.csv"
    if not f.exists():
        return {}
    with f.open() as stream:
        return {int(row["budget"]):row for row in csv.DictReader(stream) if row["bank"]==bank and
                row["condition"]==case and row["method"]==method and row["seed"]=="0" and row["annotation_sha256"]==pin}


def run(bank):
    _,_,view,_,ann,_,truth=boot.t.archive(bank)
    meta=json.loads((BASE/bank/"evaluation_manifest.json").read_text())
    assert boot.t.sha(view/"test_targets.npy")==meta["test_targets_sha256"]
    assert len(np.unique(truth,return_counts=True)[1])==(50 if bank=="imagenet50" else 100)
    assert len(set(np.unique(truth,return_counts=True)[1]))==1
    log=[]
    output=[]
    todo=[]
    for case in (["clean"] if bank=="imagenet50" else ["clean","cifar100n"]):
        pin=ann[case][1]
        assert pin==meta["annotations"][case][1]
        methods=set(PAIRS[bank]).union(*PAIRS[bank].values())
        tables={m:read(bank,case,m,pin) for m in methods}
        cache={}
        for m in sorted(methods):
            for b,row in sorted(tables[m].items()):
                if b>1400:continue
                key=row["membership_key"]
                if not key or key in cache:continue
                boot.ROOT=FOLDERS.get(m,BASE)
                pred=boot.find_native(bank,case,m,b,key)
                if pred is None and case=="clean":
                    pred=predict(bank,m,b,key)
                if pred is None:continue
                assert pred.shape==truth.shape
                cache[key]=(pred==truth).astype(np.float64)
        for m,table in tables.items():
            for b,row in table.items():
                if b>1400:continue
                key=row["membership_key"]
                if key in cache:
                    np.testing.assert_allclose(100*cache[key].mean(),float(row["mlp"]),atol=1e-5,rtol=0)
                log.append(dict(bank=bank,condition=case,budget=b,method=m,membership_key=key,
                                verified=int(key in cache),mlp=row["mlp"]))
        for arm,refs in PAIRS[bank].items():
            for ref in refs:
                diffs=[]
                for b in range(100,1401,100):
                    own=tables[arm].get(b)
                    other=tables[ref].get(b)
                    if not own or not other:continue
                    x,y=own["membership_key"],other["membership_key"]
                    if x==y and x:
                        assert abs(float(own["mlp"])-float(other["mlp"]))<1e-5
                        diffs.append(np.zeros(len(truth)))
                    elif x in cache and y in cache:
                        diffs.append(100*(cache[x]-cache[y]))
                row=dict(bank=bank,condition=case,candidate=arm,reference=ref,measured=len(diffs),
                         test_images=len(truth),resamples=REPEATS,seed=SEED,mean_pp="",lo95_pp="",hi95_pp="")
                if len(diffs)==14:todo.append((row,np.mean(diffs,axis=0)))
                output.append(row)
    if todo:
        means,bounds=intervals(np.stack([d for _,d in todo],axis=1),truth)
        for i,(row,_) in enumerate(todo):
            row.update(mean_pp=float(means[i]),lo95_pp=float(bounds[0,i]),hi95_pp=float(bounds[1,i]))
    boot.write_csv(ROOT/bank/"image_pairs.csv",log)
    boot.write_csv(ROOT/bank/"test_intervals.csv",output)
    print(bank,len(todo),"complete paired curves of",len(output))


if __name__=="__main__":run(sys.argv[1])
