"""Export independently checkable acquisition-only certificates before model scores."""
import hashlib
from pathlib import Path

import numpy as np

from intervention import SUPPORT, UNIT
from study import ROOT, archive, check_anchors, order_dir, release, write_table


def integer_sha(values):
    return hashlib.sha256(np.asarray(values,dtype="<i8").tobytes()).hexdigest()


def main():
    check_anchors()
    released = release.ROOT/"trajectories"/f"clean_{release.METHOD}"
    out = []
    cumulative = {name:[] for name in (SUPPORT,UNIT,release.METHOD)}
    for b in range(100,2001,100):
        relpath = Path(f"query_{b:04d}/history.npz")
        archives = {SUPPORT:archive(order_dir(SUPPORT,"clean")/relpath),
                    UNIT:archive(order_dir(UNIT,"clean")/relpath),release.METHOD:archive(released/relpath)}
        human = archive(order_dir(SUPPORT,"cifar100n")/relpath)
        if b in (100,200):
            for k in ("previous","candidate","bandwidth","temperature"):
                np.testing.assert_array_equal(archives[SUPPORT][k],archives[release.METHOD][k])
                np.testing.assert_array_equal(archives[UNIT][k],archives[release.METHOD][k])
            passthrough = archive(ROOT/"parity"/relpath)
            for k in ("picked","candidate","previous","bandwidth","temperature"):
                np.testing.assert_array_equal(passthrough[k],archives[release.METHOD][k])
        for m,h in archives.items():
            np.testing.assert_array_equal(h["previous"],np.asarray(cumulative[m],dtype=np.int64))
            cumulative[m].extend(h["picked"])
        for m,h in archives.items():
            out.append(dict(method=m,budget=b,candidates=len(h["candidate"]),bandwidth=float(h["bandwidth"]),
                            ordinary_clean_temperature=float(h["temperature"]),
                            ordinary_human_temperature=float(human["temperature"]) if m==SUPPORT else "",
                            actual_release_selected_sha256=integer_sha(h["picked"]),
                            candidate_order_sha256=integer_sha(h["candidate"]),effective_weight_sha256=h.get("weight_sha",""),
                            exact_match_pass_checked=(b in (100,200) and m==release.METHOD),
                            independent_clean_human_match=(m==SUPPORT),
                            common_purchases_with_original=len(set(cumulative[m])&set(cumulative[release.METHOD])),
                            common_purchases_with_unit=len(set(cumulative[m])&set(cumulative[UNIT]))))
    write_table(ROOT/"acquisition_audit.csv",out)
    print(len(out),"acquisition-only audit rows")


if __name__=="__main__":
    main()
