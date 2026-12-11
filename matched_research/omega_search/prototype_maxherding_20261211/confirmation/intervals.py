"""Class-stratified paired image bootstrap, keeping all draws and budgets together."""
import csv
import sys

import numpy as np

from fresh import DRAWS, PROTO, RATES, ROOT, t, write_csv


SCOPES = {"sym20_40": RATES[:3], "sym50": RATES[3:], "sym20_50": RATES}
HEADS = ("local", "global", "simple")
REPEATS = 10000
SEED = 2026121107


def read_maps(bank):
    _, _, view, eligible, _, _, truth = t.archive(bank)
    folder = ROOT.parent/"imagenet50/geometry" if bank == "imagenet50" else PROTO/"confirmation"/bank/"geometry"
    cert = t.read(folder/"manifest.json")
    maps = {}
    for m in ("local", "global"):
        files = [folder / f"{m}_{split}.npy" for split in ("train","test")]
        assert all(t.sha(p) == cert["files"][p.name] for p in files)
        maps[m] = tuple(np.load(p,mmap_mode="r") for p in files)
    raw = np.load(view/"train_features.npy",mmap_mode="r")
    test = np.load(view/"test_features.npy",mmap_mode="r")
    mean = raw.mean(axis=0)
    fns = t.original(False)
    maps["simple"] = (fns["unit"](raw-mean), fns["unit"](test-mean))
    return maps, fns["predict"], eligible, truth


def per_image_effects(bank):
    maps, predict, eligible, truth = read_maps(bank)
    totals = {c: np.zeros((len(truth),2),dtype=np.int32) for c in RATES}
    for d in DRAWS:
        root = ROOT / str(d) / bank
        manifest = t.read(root/"manifest.json")
        with (root/"readouts.csv").open() as f:
            cert = {(r["condition"],int(r["budget"])):r for r in csv.DictReader(f)}
        assert len(cert) == 56
        for c in RATES:
            with np.load(root/"orders"/c/"maxherding.npz") as archive:
                ids = archive["local"]
                known = archive["known"]
                np.testing.assert_array_equal(eligible[ids],archive["rows"])
            for b in t.BUDGETS:
                check = cert[c,b]
                assert check["annotation_sha256"] == manifest["annotations"][c]
                correct = []
                for m in HEADS:
                    matches = predict(*maps[m],ids[:b],known[:b],euclidean=m=="simple") == truth
                    np.testing.assert_allclose(matches.mean()*100,float(check[m]),atol=1e-9,rtol=0)
                    correct.append(matches.astype(np.int16))
                totals[c][:,0] += correct[0]-correct[1]
                totals[c][:,1] += correct[0]-correct[2]
    images = []
    for cases in SCOPES.values():
        across = sum(totals[c] for c in cases)
        images.append(100*across / (len(DRAWS)*len(t.BUDGETS)*len(cases)))
    return np.concatenate(images,axis=1), truth


def intervals(values,truth):
    rng = np.random.default_rng(SEED)
    classes = np.unique(truth)
    estimates = np.zeros((REPEATS,values.shape[1]))
    for c in classes:
        x = values[truth==c]
        for lo in range(0,REPEATS,100):
            hi = min(lo+100,REPEATS)
            indices = rng.integers(0,len(x),size=(hi-lo,len(x)))
            estimates[lo:hi] += x[indices].mean(axis=1) / len(classes)
    central = np.mean([values[truth==c].mean(axis=0) for c in classes],axis=0)
    bounds = np.quantile(estimates,[.025,.975],axis=0)
    return central, bounds


def run(bank):
    values,truth = per_image_effects(bank)
    mean,(lower,upper) = intervals(values,truth)
    rows=[]
    for i,(scope,cases) in enumerate(SCOPES.items()):
        for j,ref in enumerate(("global","simple")):
            k=2*i+j
            rows.append(dict(bank=bank,sample="official_test",candidate="maxherding_local",reference=ref,
                rates=scope,draws=" ".join(map(str,DRAWS)),budgets="100:100:1400",comparisons=len(cases)*2*14,
                test_count=len(truth),classes=len(np.unique(truth)),bootstrap_replicates=REPEATS,bootstrap_seed=SEED,
                mean_pp=mean[k],lo95_pp=lower[k],hi95_pp=upper[k]))
    out=ROOT/"test_intervals";out.mkdir(exist_ok=True)
    write_csv(out/f"{bank}.csv",rows)
    print(bank,len(rows),"verified paired image intervals",flush=True)


if __name__=="__main__":
    run(sys.argv[1])
