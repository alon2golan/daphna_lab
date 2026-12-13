"""Test one unchanged shared regret acquisition weight on all synthetic draws."""
import hashlib
import sys

from tasks import HERE,BANKS
from ambiguity import product


def jobs():
    for noise in ("sym","asym"):
        for rate in (30,50,20,40):
            for arm in ("cross_pc","cross_max"):
                for bank in BANKS:
                    yield bank,noise+str(rate),arm


def run(i,scope="screen"):
    bank,case,arm=list(jobs())[i]
    assert (HERE/"noisy.txt").read_text().splitlines()[i].split()==[bank,case,arm]
    assert hashlib.sha256((HERE/"run_regret.py").read_bytes()).hexdigest()=="d358687a72da5228b1361fb7837fd55c749fabda6c4d96ceb97c371b3ee7f8ab"
    assert hashlib.sha256((HERE/"regret.py").read_bytes()).hexdigest()=="2732120a808356168a624959b60e916387a41961b87dab2d1fc2649d628e27de"
    product.check()
    import run_regret as core
    core.ROOT,core.ARMS=HERE,product.ARMS
    core.run(bank,case,arm,scope,external=product.Product(arm))


if __name__=="__main__":
    if len(sys.argv)==1:
        for row in jobs(): print(*row)
    else: run(int(sys.argv[1]))
