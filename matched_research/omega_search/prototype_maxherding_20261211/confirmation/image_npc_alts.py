"""Audit two alternate readouts of each previously trained ImageNet NPC retained set."""
import csv
import sys
from pathlib import Path

import numpy as np

from fresh import P, ROOT, RATES, t, write_csv
from maxhead import membership


def run(draw):
    bank="imagenet50"
    _,_,view,eligible,_,_,truth=t.archive(bank)
    raw=np.load(view/"train_features.npy",mmap_mode="r")
    test=np.load(view/"test_features.npy",mmap_mode="r")
    mean=raw.mean(axis=0)
    original=t.original(False)
    unit=original["unit"]
    raw_unit,test_unit=unit(raw),unit(test)
    simple=unit(raw-mean),unit(test-mean)
    source=P/"prototype_fresh_imagenet_npc_20261211"
    manifest=t.read(ROOT/str(draw)/bank/"manifest.json")
    out=[]
    for case in RATES:
        obs=np.load(manifest["noise_paths"][case])
        assert t.sha(Path(manifest["noise_paths"][case]))==manifest["annotations"][case]
        for method in ("npc","weighted_npc"):
            with (source/"exports"/str(draw)/f"{case}_{method}.csv").open() as f:
                records=list(csv.DictReader(f))
            assert [int(r["budget"]) for r in records]==list(t.BUDGETS)
            for record in records:
                b=int(record["budget"])
                path=source/str(draw)/"npc_reference"/case/method/"fits"/f"{b:05d}"/"fit_inputs.npz"
                assert t.sha(path)==record["fit_sha256"] and record["annotation_sha256"]==manifest["annotations"][case]
                with np.load(path) as h:
                    ids,y,keep=h["acquired_indices"],h["observed_labels"],h["base_keep"]
                np.testing.assert_array_equal(y,obs[eligible[ids]])
                assert keep.dtype==bool and keep.any() and int(keep.sum())==int(record["retained"])
                assert membership(eligible[ids],y)==record["membership_key"]
                ix,known=ids[keep],y[keep]
                assert membership(eligible[ix],known)==record["retained_key"]
                predictions={"retained_1nn":original["classify"](test_unit,raw_unit[ix],known),
                    "simple":original["predict"](*simple,ix,known,euclidean=True)}
                out.append(dict(bank=bank,draw=draw,condition=case,acquisition=method,budget=b,seed=0,
                    annotation_sha256=record["annotation_sha256"],membership_key=record["membership_key"],
                    retained_key=record["retained_key"],fit_sha256=record["fit_sha256"],
                    **{m:100*np.mean(yhat==truth) for m,yhat in predictions.items()}))
    dest=ROOT/"image_npc_alts";dest.mkdir(exist_ok=True)
    write_csv(dest/f"{draw}.csv",out)
    print(draw,len(out),"verified retained-mask readout pairs",flush=True)


if __name__=="__main__":
    run(int(sys.argv[1]))
