"""Independent-draw source-authentic U-Herding; use the original acquisition classifier."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import controls as core

BASE=Path(__file__).resolve().parent
P=BASE.parent
CASES=("sym20","sym30","sym40","sym50")
DRAWS=(2026121201,2026121202)
CONTEXT=core.archive


def fresh_input(bank,draw,c):
    src,view,elig,ann,obs,truth=CONTEXT(bank)
    if bank=="imagenet50":
        entry=json.loads((BASE/"image_draws.json").read_text())[str(draw)][c]
        full=Path(entry["full"]); h=entry["full_sha256"]
    else:
        inputs=P/"prototype_fresh_draws_20261211"/str(draw)/bank/"inputs"
        meta=json.loads((inputs/"inputs.json").read_text())
        np.testing.assert_array_equal(np.load(inputs/"global_rows.npy"),elig)
        entry=meta["annotations"][c]
        full=Path(entry["full"]);h=entry["full_sha256"]
        assert core.transfer.sha(inputs/f"{c}.npy")==entry["subset_sha256"]
        np.testing.assert_array_equal(np.load(inputs/f"{c}.npy"),np.load(full)[elig])
    assert core.transfer.sha(full)==h and h!=ann[c][1]
    assert np.load(full).shape==np.load(ann["clean"][0]).shape
    ann={**ann,c:(full,h)};obs={**obs,c:np.load(full)[elig]}
    return src,view,elig,ann,obs,truth


def run(bank,draw,c,method):
    assert c in CASES and draw in DRAWS
    context=fresh_input(bank,draw,c)
    src,_,eligible,ann,obs,_=context
    core.ROOT=BASE/"fresh"/str(draw)
    core.ROOT.mkdir(parents=True,exist_ok=True)
    empty=core.ROOT/"reuse.csv"
    with core.worker.lock(core.ROOT/"reuse.lock"):
        if not empty.exists():empty.write_text(",".join(core.FIELDS)+"\n")
    core.archive=lambda name:context
    if method=="released_uherding":core.released(bank,c)
    else:
        import fresh_full
        fresh_full.acquire(bank,c,context)
    order=core.path(bank,c,method)
    with np.load(order) as d:
        np.testing.assert_array_equal(d["rows"],eligible[d["local"]])
        np.testing.assert_array_equal(d["known"],obs[c][d["local"]])
    if bank=="imagenet50":
        image_in=core.ROOT/bank/"matched_input"
        image_in.mkdir(exist_ok=True,parents=True)
        with core.worker.lock(image_in/"assembly.lock"):
            for name in ("eligible.npy","validation.npy"):
                fn=image_in/name
                if not fn.exists():fn.symlink_to((src/"inputs"/name).resolve())
            target=image_in/(c+".npy")
            if not target.exists():target.symlink_to(ann[c][0].resolve())
            assert target.resolve()==ann[c][0].resolve()
            hashes={k:v["full_sha256"] for k,v in json.loads((BASE/"image_draws.json").read_text())[str(draw)].items()}
            temp=image_in/"hashes.pending";temp.write_text(json.dumps(hashes));temp.replace(image_in/"annotation_hashes.json")
    else:image_in=None
    core.PRIORITY=[200,400,800,1400];core.BUDGETS=core.PRIORITY
    core.fit(bank,c,method,fresh_image_inputs=image_in,fresh_draw=draw)
    print("Completed independent released-U native readouts",bank,draw,c,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--method",choices=("released_uherding","uherding"),default="released_uherding");p.add_argument("bank");p.add_argument("draw",type=int);p.add_argument("condition")
    a=p.parse_args();run(a.bank,a.draw,a.condition,a.method)
