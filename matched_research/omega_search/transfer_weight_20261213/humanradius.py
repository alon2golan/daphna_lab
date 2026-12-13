"""Complete the matched official human-label condition of each purity-radius curve."""
import sys

from tasks import HERE, GRID, SCREEN
from symmetric import HUMAN, scores


def run(i):
    import stress
    bank=("byol","simclr")[i]
    job=("calibrated",bank,"cifar100n","calreg_pc")
    assert (HERE/"humanradius.txt").read_text().splitlines()[i]==bank
    stress_index=list(stress.jobs()).index(job)
    path=HERE/bank/"native/cifar100n_calreg_pc.csv"
    before=scores(path)
    assert set(SCREEN)<=set(before) and all(v["annotation_sha256"]==HUMAN for v in before.values())
    import run_regret as core
    core.t.CASES=core.base.CASES
    _,_,_,eligible,ann,observed,_=core.t.archive(bank)
    assert ann["cifar100n"][1]==HUMAN
    import numpy as np
    with np.load(HERE/bank/"evaluation/orders/cifar100n/calreg_pc.npz") as h:
        np.testing.assert_array_equal(eligible[h["local"]],h["rows"])
        np.testing.assert_array_equal(observed["cifar100n"][h["local"]],h["known"])
    stress.run(stress_index,"full")
    after=scores(path)
    assert set(after)==set(GRID) and all(after[k]==v for k,v in before.items())
    assert all(v["annotation_sha256"]==HUMAN for v in after.values())


if __name__=="__main__":run(int(sys.argv[1]))
