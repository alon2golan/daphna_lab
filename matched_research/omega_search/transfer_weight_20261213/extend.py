"""Fit the missing MLP checkpoints of frozen histories, without writing to prior runs."""
import csv
import hashlib
import importlib.util
import shutil
import sys

import numpy as np

from tasks import HERE, cells, SCREEN, GRID

EVAL = HERE.parent/"graph_variance_weight_20261211"/"evaluate.py"


def run(index, group="extend", allowed=None, root=HERE):
    assert hashlib.sha256(EVAL.read_bytes()).hexdigest() == "9286d9f853fa15b75eb79875519d78ee8469046c4c3b2988b96348dd0a38f92a"
    spec = importlib.util.spec_from_file_location("frozen_eval", EVAL)
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    study,bank,case,arm = (HERE/f"{group}.txt").read_text().splitlines()[index].split()
    assert (study,bank,case,arm) in (cells() if allowed is None else allowed)
    ev.ROOT = root
    _,src,view,eligible,ann,observed,truth = ev.t.archive(bank)
    old = HERE.parent/study/bank
    new = root/bank
    meta = ev.t.read(new/"evaluation_manifest.json")
    assert meta["feature_sha256"] == ev.t.sha(view/"train_features.npy")
    assert meta["annotations"][case][1] == ann[case][1]
    assert meta == ev.t.read(old/"evaluation_manifest.json")
    path = f"evaluation/orders/{case}/{arm}.npz"
    with np.load(old/path) as h:
        ids,rows,labels = h["local"],h["rows"],h["known"]
        np.testing.assert_array_equal(eligible[ids], rows)
        np.testing.assert_array_equal(observed[case][ids], labels)
        assert len(set(ids)) == len(ids) == 1400
    for name,expected in [("nearest",GRID),("native",SCREEN)]:
        file = f"{name}/{case}_{arm}.csv"
        with (old/file).open() as f:
            records = list(csv.DictReader(f))
        assert tuple(sorted(int(r["budget"]) for r in records)) == expected
        for r in records:
            b = int(r["budget"])
            assert r["annotation_sha256"] == ann[case][1] and r["seed"] == "0"
            assert r["membership_key"] == ev.membership(rows[:b],labels[:b])
            assert int(r["test_count"]) == len(truth)
        (new/name).mkdir(exist_ok=True)
        if not (new/file).exists():
            shutil.copyfile(old/file,new/file)
    (new/path).parent.mkdir(exist_ok=True,parents=True)
    if not (new/path).exists():
        shutil.copyfile(old/path,new/path)
    assert ev.t.sha(old/path) == ev.t.sha(new/path)
    ev.fit(bank,arm,case,"full")


if __name__=="__main__":
    run(int(sys.argv[1]))
