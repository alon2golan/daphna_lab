"""Score the remaining ten checkpoints after verifying the frozen screen."""
import csv
import sys
import numpy as np

from tasks import GRID,SCREEN,HERE
from vote import ROOT,jobs,run,multiclass,opportunity


def finish(i,group="votefull"):
    rows=[tuple(r.split()) for r in (HERE/(group+".txt")).read_text().splitlines()]
    assert set(rows)<=(set(jobs())|set(multiclass.jobs())|set(opportunity.jobs())) and len(rows)==len(set(rows))
    bank,case,arm=rows[i]
    path=ROOT/bank
    import run_regret as core
    _,src,view,eligible,ann,observed,truth=core.t.archive(bank)
    with np.load(path/"evaluation"/"orders"/case/(arm+".npz")) as f:
        local,order,y=f["local"],f["rows"],f["known"]
    assert len(order)==len(set(order))==1400
    np.testing.assert_array_equal(order,eligible[local])
    np.testing.assert_array_equal(y,observed[case][local])
    def audit(folder):
        with (path/folder/(case+"_"+arm+".csv")).open() as file:
            data={int(r["budget"]):r for r in csv.DictReader(file)}
        for b,r in data.items():
            assert r["membership_key"]==core.membership(order[:b],y[:b])
            assert r["annotation_sha256"]==ann[case][1] and int(r["test_count"])==len(truth)
        return data
    before=audit("native")
    assert set(SCREEN)<=set(before) and tuple(sorted(audit("nearest")))==GRID
    run(i,stage="full",group=group)
    after=audit("native")
    assert tuple(sorted(after))==GRID and all(after[k]==v for k,v in before.items())
    print(bank,case,arm,"verified all 14 frozen prefixes")


if __name__=="__main__":finish(int(sys.argv[1]))
