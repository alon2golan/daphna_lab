"""Recount all prediction vectors, pairing both methods and budgets on each test image."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent
BASE = PROJECT/"graph_variance_weight_20261211"
sys.path.insert(0, str(BASE))
import bootstrap as boot
from intervals import intervals, REPEATS, SEED

BUDGETS = range(100, 1401, 100)
PARENTS = ("probcover", "maxherding", "uherding")
ARMS = ("shared_pc", "independent_pc")


def rows(file, bank, method, pin):
    with file.open() as stream:
        keep = {int(r["budget"]): r for r in csv.DictReader(stream)
                if r["bank"] == bank and r["method"] == method and r["condition"] == "clean"
                and r["annotation_sha256"] == pin and r["seed"] == "0" and int(r["budget"]) in BUDGETS}
    assert set(keep) == set(BUDGETS), (bank, method, sorted(keep))
    return keep


def predict(bank, m, b, key):
    boot.ROOT = HERE if m in ARMS else BASE
    pred = boot.find_native(bank, "clean", m, b, key)
    if pred is not None or bank != "imagenet50":
        return pred
    for directory in [PROJECT/"imagenet50_covsplit_20261208", BASE/bank/"evaluation",
                      PROJECT/"hierarchy_coverage_20261212"/bank/"evaluation"]:
        f = directory/"scores"/(key+".predictions.npy")
        if f.is_file():
            return np.load(f)
    hh = PROJECT/"hierarchy_coverage_20261212"
    receipt = hh/bank/f"clean_parent_replay_{m}.json"
    if receipt.is_file():
        replay = json.loads(receipt.read_text()).get(str(b), {})
        if replay.get("exact") and replay["membership"] == key:
            file = hh/"parent_replay"/bank/"evaluation/scores"/(key+".predictions.npy")
            assert boot.t.sha(file) == replay["prediction_sha256"]
            return np.load(file)
    return None


def run(bank):
    folder = HERE/bank
    meta = json.loads((folder/"evaluation_manifest.json").read_text())
    _,_,view,_,ann,_,y = boot.t.archive(bank)
    assert ann["clean"][1] == meta["annotations"]["clean"][1]
    assert boot.t.sha(view/"test_targets.npy") == meta["test_targets_sha256"]
    assert len(np.unique(y)) == (50 if bank=="imagenet50" else 100)
    assert len(set(np.unique(y, return_counts=True)[1])) == 1
    scores, correct, log = {}, {}, []
    # Recover the exact parent when its checkpoint was reused at the 100-label tie.
    archived = {}
    for method in (*PARENTS, *ARMS):
        loc = BASE/"archive_native.csv" if method in PARENTS else folder/"native"/f"clean_{method}.csv"
        table = rows(loc, bank, method, ann["clean"][1])
        for b, row in table.items():
            k = row["membership_key"]
            assert k and len(k) == 64
            scores[method,b] = float(row["mlp"])
            pred = archived.get((b,k))
            if pred is None:
                pred = predict(bank, method, b, k)
            digest = ""
            if pred is not None:
                assert pred.shape == y.shape
                np.testing.assert_allclose(100*np.mean(pred == y), scores[method,b], atol=1e-5, rtol=0)
                archived[b,k] = pred
                correct[method,b] = (pred == y).astype(float)
                digest = hashlib.sha256(pred.astype("<i8").tobytes()).hexdigest()
            log.append(dict(bank=bank, method=method, budget=b, membership_key=k,
                            accuracy=scores[method,b], prediction_sha256=digest))
    boot.write_csv(folder/"clean_vectors.csv", log)
    results, pending = [], []
    for ref in ("probcover","independent_pc","best_three"):
        pairs = []
        for b in BUDGETS:
            other = max(PARENTS, key=lambda j:scores[j,b]) if ref == "best_three" else ref
            own = correct.get(("shared_pc",b))
            base = correct.get((other,b))
            if own is not None and base is not None:
                pairs.append(100*(own-base))
        record = dict(bank=bank, candidate="shared_pc", reference=ref, cells=len(pairs), required=14,
                      test_images=len(y), resamples=REPEATS, seed=SEED, mean_pp="", lo95_pp="", hi95_pp="")
        if len(pairs)==14:
            pending.append((record, np.mean(pairs,axis=0)))
        results.append(record)
    if pending:
        means, bounds = intervals(np.stack([v for _,v in pending], axis=1), y)
        for i,(rec,_) in enumerate(pending):
            rec.update(mean_pp=float(means[i]), lo95_pp=float(bounds[0,i]), hi95_pp=float(bounds[1,i]))
    boot.write_csv(folder/"clean_intervals.csv", results)
    print(bank, len(correct), "verified test vectors", [(r["reference"],r["cells"]) for r in results])


if __name__=="__main__":
    run(sys.argv[1])
