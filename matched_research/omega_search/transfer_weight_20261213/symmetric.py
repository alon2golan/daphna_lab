"""Extend only MLP evaluation, verifying all original screen scores and histories."""
import csv
import hashlib
import sys

import numpy as np

from tasks import HERE,GRID,SCREEN,BANKS
HUMAN="fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319"


def jobs():
    for rate in (20,30,50,40):
        for bank in BANKS:
            for arm in ("cross_pc","cross_max"):
                yield bank,"sym"+str(rate),arm


def scores(path):
    with path.open() as stream:
        rows=list(csv.DictReader(stream))
    d={int(r["budget"]):r for r in rows}
    assert len(rows)==len(d)
    return d


def run(i,group="symmetric"):
    assert group in ("symmetric","asymmetric")
    bank,case,arm=list(jobs())[i]
    if group=="asymmetric":case="a"+case
    row=(HERE/(group+".txt")).read_text().splitlines()[i]
    assert row.split()==[bank,case,arm] and row in (HERE/"noisy.txt").read_text().splitlines()
    assert hashlib.sha256((HERE/"run_regret.py").read_bytes()).hexdigest()=="d358687a72da5228b1361fb7837fd55c749fabda6c4d96ceb97c371b3ee7f8ab"
    import run_regret as core
    core.ROOT,core.ARMS=HERE,("cross_pc","cross_max")
    core.t.CASES=core.base.CASES
    _,src,view,eligible,ann,obs,truth=core.t.archive(bank)
    if bank!="imagenet50":
        assert ann["cifar100n"][1]==HUMAN
        paired=scores(HERE/bank/"native"/f"cifar100n_{arm}.csv")
        assert sorted(paired)==list(GRID) and all(r["annotation_sha256"]==HUMAN for r in paired.values())
    path=HERE/bank/"native"/f"{case}_{arm}.csv"
    before=scores(path)
    assert set(SCREEN)<=set(before)<=set(GRID)
    with np.load(HERE/bank/"evaluation"/"orders"/case/f"{arm}.npz") as order:
        ids,rows,y=order["local"],order["rows"],order["known"]
    np.testing.assert_array_equal(eligible[ids],rows)
    np.testing.assert_array_equal(obs[case][ids],y)
    assert len(set(ids))==len(rows)==1400
    near=scores(HERE/bank/"nearest"/path.name)
    for b in GRID:
        assert near[b]["annotation_sha256"]==ann[case][1]
        assert near[b]["membership_key"]==core.membership(rows[:b],y[:b])
    if len(before)<14:core.run(bank,case,arm,"full")
    after=scores(path)
    assert set(after)==set(GRID)
    for b,r in after.items():
        assert r["membership_key"]==near[b]["membership_key"] and r["annotation_sha256"]==ann[case][1]
        assert r["seed"]=="0" and int(r["test_count"])==len(truth)
        if b in before:
            assert r==before[b]


if __name__=="__main__":
    if len(sys.argv)==1:
        for row in jobs():print(*row)
    else:run(int(sys.argv[1]))
