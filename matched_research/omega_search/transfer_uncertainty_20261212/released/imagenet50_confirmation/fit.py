"""Fill only unmeasured budgets on two fixed released-selector trajectories."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
SCREEN = ROOT.parent
sys.path.insert(0, str(SCREEN))
from study import lab


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fit(index):
    case,method=[(f"sym{e}",m) for e in (20,30,40,50) for m in ("paired_margin","point_conf")][index]
    bank="imagenet50"
    assert lab.torch.cuda.get_device_name(0)=="NVIDIA A10"
    assert sha(lab.SOURCE/"evaluate.py")=="9286d9f853fa15b75eb79875519d78ee8469046c4c3b2988b96348dd0a38f92a"
    name=f"{case}_{method}"
    folder=SCREEN/bank
    cert=json.loads((folder/"certificates"/(name+".json")).read_text())
    assert (cert["bank"],cert["method"],cert["condition"])==(bank,method,case)
    assert len(cert["rounds"])==14 and all(t["device"]=="NVIDIA A10" for t in cert["rounds"])
    order=folder/"evaluation/orders"/case/(method+".npz")
    with np.load(order,allow_pickle=False) as f:
        assert lab.sha(f["local"])==cert["local_order_sha256"]
        assert len(np.unique(f["rows"]))==len(f["known"])==1400
    original=folder/"native"/(name+".csv")
    with original.open() as f:
        before={int(r["budget"]):r for r in csv.DictReader(f)}
    assert sorted(before)==[100,400,800,1400]
    assert all(r["annotation_sha256"]==cert["annotation_sha256"] for r in before.values())
    target=ROOT/bank/"native"/original.name
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():
        pending=target.with_suffix(".pending")
        shutil.copyfile(original,pending)
        pending.replace(target)
    lab.ROOT=ROOT
    lab.fit(bank,case,method,"full")
    with target.open() as f:
        after={int(r["budget"]):r for r in csv.DictReader(f)}
    assert sorted(after)==list(range(100,1401,100))
    assert all(after[b]==r for b,r in before.items())
    print(case,method,"all checkpoints verified",flush=True)


if __name__=="__main__":
    fit(int(sys.argv[1]))
