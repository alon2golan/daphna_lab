"""The fourth reference, with an independent release candidate permutation."""
import sys
from releasecheck import jobs,run,PLAIN,HERE


def controls():
    for bank,case,seed,arm in jobs():
        if seed=="1" and arm==PLAIN:yield bank,case,"3",arm


if __name__=="__main__":
    if len(sys.argv)==1:
        for row in controls():print(*row)
    else:
        assert (HERE/"validu.txt").read_text().splitlines()==[" ".join(r) for r in controls()]
        run(int(sys.argv[1]),"validu")
