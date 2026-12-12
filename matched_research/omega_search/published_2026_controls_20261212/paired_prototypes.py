"""Apply the exact frozen prototype heads to DAEM and MaxHerding on their own orders."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
PROJECTS = ROOT.parent
sys.path.insert(0, str(PROJECTS/"prototype_maxherding_20261211"))
import maxhead
from original_bank import CASES, BUDGETS, write_rows


def compare(bank):
    t = maxhead.t
    t.CASES = CASES
    _, src, view, eligible, ann, obs, truth = t.archive(bank)
    frozen = t.original(False)
    geometry = (PROJECTS/"prototype_maxherding_20261211"/bank/"geometry" if bank == "imagenet50"
                else PROJECTS/"prototype_transfer_20261211/confirmation"/bank/"geometry")
    cert = json.loads((geometry/"manifest.json").read_text())
    features = {}
    for method in ("local","global"):
        paths = [geometry/f"{method}_{split}.npy" for split in ("train","test")]
        assert all(t.sha(path)==cert["files"][path.name] for path in paths)
        features[method] = [np.load(path,mmap_mode="r") for path in paths]
    archive = PROJECTS/"prototype_maxherding_20261211"/bank/"accuracy.csv"
    with archive.open() as file:
        prev = {(r["condition"],int(r["budget"])):r for r in csv.DictReader(file) if r["sample"]=="official_test"}
    original = maxhead.read_order(bank,src,"clean","maxherding",eligible)
    scores = []
    for case, noise in obs.items():
        path = ROOT/bank/"evaluation/orders"/case/"published_daem_margin.npz"
        if not path.exists():
            continue
        with np.load(path) as order:
            observed = order["known"]
            selected = order["local"]
            np.testing.assert_array_equal(eligible[selected],order["rows"])
            np.testing.assert_array_equal(noise[selected],observed)
        assert len(np.unique(selected))==len(original)==1400
        for b in BUDGETS:
            previous = prev.get((case,b))
            for name in ("global","local"):
                top = []
                for ids in (original[:b], selected[:b]):
                    top.append(100*np.mean(frozen["predict"](*features[name],ids,noise[ids])==truth))
                if previous:
                    assert previous["annotation_sha256"]==ann[case][1]
                    np.testing.assert_allclose(top[0],float(previous[name+"_overall"]),atol=1e-6,rtol=0)
                scores.append(dict(bank=bank,condition=case,seed=0,budget=b,annotation_sha256=ann[case][1],
                    test_count=len(truth),head=name,maxherding_accuracy=top[0],daem_accuracy=top[1],
                    maxherding_minus_daem_pp=round(top[0]-top[1],6),maxherding_membership=maxhead.membership(eligible[original[:b]],noise[original[:b]]),
                    daem_membership=maxhead.membership(eligible[selected[:b]],observed[:b]),replayed_existing_max_archive=bool(previous)))
        write_rows(ROOT/bank/"matched_prototypes.csv",scores)
    print(bank,"prototype comparisons",len(scores),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("bank",choices=("simclr","imagenet50"))
    compare(parser.parse_args().bank)
