"""Score only the missing checkpoints from already frozen acquisition histories."""
import hashlib
import importlib.util
import sys

import numpy as np

from extend import EVAL
from symmetric import scores, HUMAN
from tasks import HERE, BANKS, CASES, SCREEN, GRID


def jobs():
    for case in CASES:
        for method in ("direct_pc","sharedgini_pc","either_pc","direct_max","sharedgini_max","either_max"):
            for bank in BANKS:
                if bank=="imagenet50" and (case=="cifar100n" or method=="either_max"):
                    continue
                yield bank,case,method


def verified_order(ev,bank,case,method,eligible,ann,obs,truth):
    name=f"{case}_{method}.csv"
    path=HERE/bank/"native"/name
    before=scores(path)
    assert set(SCREEN)<=set(before)<=set(GRID)
    near=scores(HERE/bank/"nearest"/name)
    assert sorted(near)==list(GRID)
    frozen=HERE/bank/"evaluation"/"orders"/case/f"{method}.npz"
    with np.load(frozen,allow_pickle=False) as order:
        ids,rows,y=order["local"],order["rows"],order["known"]
    assert len(set(ids))==len(rows)==1400 and ids.min()>=0
    np.testing.assert_array_equal(eligible[ids],rows)
    np.testing.assert_array_equal(obs[case][ids],y)
    for b,row in near.items():
        assert row["annotation_sha256"]==ann[case][1]
        assert (row["bank"],row["condition"],row["method"])==(bank,case,method)
        assert row["seed"]=="0" and int(row["test_count"])==len(truth)
        assert row["membership_key"]==ev.membership(rows[:b],y[:b])
        if b in before:
            assert all(before[b][k]==v for k,v in row.items() if k!="one_nn")
    return path,before,frozen,ev.t.sha(frozen)


def run(i,group="fullpair"):
    lines=[tuple(row.split()) for row in (HERE/f"{group}.txt").read_text().splitlines()]
    assert len(lines)==len(set(lines))
    if group=="fullpair":
        assert lines==list(jobs())
    bank,case,method=lines[i]
    assert bank in BANKS and case in CASES and not (bank=="imagenet50" and case=="cifar100n")
    if bank!="imagenet50":
        assert all((bank,x,method) in lines for x in CASES)
    assert hashlib.sha256(EVAL.read_bytes()).hexdigest()=="9286d9f853fa15b75eb79875519d78ee8469046c4c3b2988b96348dd0a38f92a"
    spec=importlib.util.spec_from_file_location("matched_native",EVAL)
    ev=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    ev.ROOT=HERE
    _,src,view,eligible,ann,obs,truth=ev.t.archive(bank)
    meta=ev.t.read(HERE/bank/"evaluation_manifest.json")
    assert meta["feature_sha256"]==ev.t.sha(view/"train_features.npy")
    assert meta["test_targets_sha256"]==ev.t.sha(view/"test_targets.npy")
    if bank!="imagenet50":
        assert ann["cifar100n"][1]==HUMAN
    data=(ev,bank,case,method,eligible,ann,obs,truth)
    path,before,frozen,digest=verified_order(*data)
    if len(before)<len(GRID):
        ev.fit(bank,method,case,"full")
    final,after,order,digest_after=verified_order(*data)
    assert path==final and order==frozen and digest_after==digest
    assert set(after)==set(GRID) and all(after[k]==v for k,v in before.items())
    print(bank,case,method,"unchanged screening rows, verified 14 prefixes")


if __name__=="__main__":
    if len(sys.argv)==1:
        for row in jobs():print(*row)
    else:run(int(sys.argv[1]))
