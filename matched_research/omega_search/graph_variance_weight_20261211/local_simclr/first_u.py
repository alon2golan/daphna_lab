"""Fill the cold-start U row only after verifying global rows, annotations, and native fit key."""
import json
import sys
from pathlib import Path
import numpy as np
from nearest import ROOT,DATA,save
sys.path.insert(0,str(Path.home()/".codex/worktrees/cifar100-herding-20261119/daphna_lab"))
from deep_al.vast_noisy.herding20261119.study import membership_key


def run():
    source=ROOT/"native/clean_0_100_maxherding.json"
    row=json.loads(source.read_text())
    assert (row["budget"],row["condition"],row["draw"],row["seed"])==(100,"clean",0,0)
    eligible=np.load(DATA/"eligible_rows.npy")
    y=np.load(DATA/"observed_clean_0.npy")
    m=eligible[np.load(DATA/"orders/maxherding.npy")[:100]]
    u=eligible[np.load(DATA/"orders/uherding_clean_0.npy")[:100]]
    np.testing.assert_array_equal(m,u)
    np.testing.assert_array_equal(y[m],y[u])
    key=membership_key(u,y[u])
    assert key==membership_key(m,y[m])==row["membership_key"]
    cached=json.loads((DATA/"native_cache"/(key+".json")).read_text())
    assert cached["accuracy"]==row["accuracy"] and cached["best_epoch"]==row["best_epoch"]
    target=ROOT/"native/clean_0_100_uherding.json"
    tmp=target.with_suffix(".reuse.pending")
    tmp.write_text(json.dumps(dict(row,method="uherding")))
    tmp.replace(target)
    save(ROOT/"native.csv",[json.loads(p.read_text()) for p in sorted(target.parent.glob("*.json"))])
    print(key,cached)


if __name__=="__main__":run()
