from pathlib import Path
import csv
import time
import json
import sys
import tempfile
import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT.parent / "graph_variance_weight_20261211/portable_full"
sys.path.insert(0, str(REFERENCE))
from evaluate_full import DATA, config, native, nearest
import selector
from prepare import ex

CASES = [("clean", 0), *[("sym"+str(p), 2026121203) for p in (20,30,40,50)], ("cifar100n", 0)]
BUDGETS = (100, 400, 800, 1400)


def weights(matrix, chosen, labels, classes):
    n = matrix.shape[1]
    counts = np.bincount(labels, minlength=classes)
    if not len(chosen) or (counts > 0).all():
        return np.ones(n)
    sort = np.argsort(chosen)
    singleton = counts[labels[sort]] == 1
    weight = np.ones(n)
    for start in range(0, n, 1024):
        end = min(n, start+1024)
        similarity = matrix[chosen[sort], start:end]
        neighbors = np.argsort(-similarity, axis=0, kind="stable")[:13]
        weight[start:end] += singleton[neighbors].mean(axis=0)
    return weight


def acquire(matrix, edges, first, observed):
    chosen = first.copy()
    covered = matrix[first].max(axis=0).astype(float)
    while len(chosen) < max(BUDGETS):
        weight = weights(matrix, chosen, observed[chosen], 100)
        batch = selector.gaussian_batch(edges, covered, chosen, weight, 100)
        chosen = np.r_[chosen, batch]
    assert len(np.unique(chosen)) == len(chosen)
    return chosen


def native_score(chosen, observed, x, val, vy, test, test_y, cfg):
    b = len(chosen)
    features = np.r_[x[chosen], val]
    q = np.full((len(features),100), .01, np.float32)
    conf = np.ones(len(features), np.float32)
    vi = np.arange(b,len(features))
    group = native.membership.make(q,conf,np.zeros(len(features),bool),np.arange(b),observed,vi,"observed_ce")
    with tempfile.TemporaryDirectory() as tmp:
        model,_ = native.training.fit(features,100,group,q,conf,vi,vy,test,cfg,Path(tmp)/"fit",device="cpu")
        pred = native.evaluate.logits(model,native.norm(test),device="cpu").argmax(1)
    return 100*np.mean(pred==test_y)


def main():
    meta = json.loads((REFERENCE/"manifest.json").read_text())
    clean = np.load(DATA/"train_targets.npy")
    np.testing.assert_array_equal(np.load(ex.DATA/"human/clean.npy"),clean)
    np.testing.assert_array_equal(np.load(ex.DATA/"human/human.npy"), np.load(DATA/"observed_cifar100n_0.npy"))
    ids = np.load(DATA/"eligible_rows.npy")
    matrix = np.load(DATA/"kernel.npy",mmap_mode="r")
    base = np.load(DATA/"orders/maxherding.npy")
    edges = sparse.load_npz(DATA/"unit_positive_edges.npz")
    covered = matrix[base[:100]].max(axis=0).astype(float)
    np.testing.assert_array_equal(selector.gaussian_batch(edges,covered,base[:100],np.ones(len(ids)),100),base[100:200])
    orders = ROOT/"orders"; orders.mkdir(exist_ok=True)
    for c,d in CASES:
        path = orders/(c+".npy")
        if not path.exists():
            observed = np.load(DATA/f"observed_{c}_{d}.npy")[ids]
            result = acquire(matrix,edges,base[:100],observed)
            tmp = path.with_suffix(".pending.npy"); np.save(tmp,result);tmp.replace(path)
            print("Acquired",c,len(result),flush=True)
    x=np.load(DATA/"eligible.npy"); val=np.load(DATA/"validation.npy");vy=clean[np.load(DATA/"validation_rows.npy")]
    test=np.load(DATA/"test.npy");truth=np.load(DATA/"test_targets.npy");cfg=config()
    results=[];coverage=[]
    for c,d in CASES:
        h=np.load(orders/(c+".npy"))
        annotation_file=DATA/f"observed_{c}_{d}.npy"
        assert ex.sha(annotation_file)==meta["labels"][f"{c}_{d}"]
        observed=np.load(annotation_file)[ids]
        for b in range(100,1401,100):
            for name,order in (("discovery_mass",h),("maxherding",base)):
                previous=len(np.unique(clean[ids[order[:b-100]]]))
                now=len(np.unique(clean[ids[order[:b]]]))
                coverage.append(dict(condition=c,budget=b,method=name,true_classes=now,new_true_classes=now-previous,
                                     observed_classes=len(np.unique(observed[order[:b]]))))
        for b in BUDGETS:
            while True:
                with (REFERENCE/"native.csv").open() as source:
                    controls={r["method"]:r for r in csv.DictReader(source) if r["condition"]==c and int(r["budget"])==b and int(r["draw"])==d}
                if "maxherding" in controls:
                    break
                time.sleep(30)
            for ref in controls:
                assert controls[ref]["annotation_sha256"]==meta["labels"][f"{c}_{d}"]
            assert controls["maxherding"]["membership_key"]==native.study.membership_key(ids[base[:b]],observed[base[:b]])
            selected=h[:b]; key=native.study.membership_key(ids[selected],observed[selected])
            matches=[float(r["accuracy"]) for r in controls.values() if r["membership_key"]==key]
            f=orders/(f"{c}_{b}_{key}.json")
            if matches: score=matches[0]
            elif f.is_file(): score=json.loads(f.read_text())
            else:
                score=native_score(selected,observed[selected],x,val,vy,test,truth,cfg)
                tmp=f.with_suffix(".pending");tmp.write_text(json.dumps(score));tmp.replace(f)
            record=dict(condition=c,draw=d,budget=b,seed=0,annotation_sha256=controls["maxherding"]["annotation_sha256"],
                        membership_key=key,accuracy=score)
            for ref in ("maxherding","uherding","probcover"):
                record[ref]=controls[ref]["accuracy"] if ref in controls else ""
                record["delta_"+ref]=score-float(record[ref]) if ref in controls else ""
            results.append(record)
            nearest.save(ROOT/"paired.csv",results)
            print("MLP",c,b,record["delta_maxherding"],flush=True)
        nearest.save(ROOT/"coverage.csv",coverage)
    while any(row["uherding"]=="" or row["probcover"]=="" for row in results):
        with (REFERENCE/"native.csv").open() as source:
            controls={(r["method"],r["condition"],int(r["budget"]),int(r["draw"])):r for r in csv.DictReader(source)}
        missing=False
        for row in results:
            for ref in ("probcover","uherding"):
                key=(ref,row["condition"],row["budget"],row["draw"])
                if key in controls:
                    control=controls[key]
                    assert control["annotation_sha256"]==row["annotation_sha256"]
                    row[ref]=control["accuracy"]
                    row["delta_"+ref]=row["accuracy"]-float(row[ref])
                else:
                    missing=True
        nearest.save(ROOT/"paired.csv",results)
        if missing:
            time.sleep(30)


if __name__ == "__main__":
    main()
