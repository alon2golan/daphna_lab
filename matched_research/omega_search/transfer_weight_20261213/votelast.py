"""Expand the remaining clean qualifiers after finishing the initial screen."""
import csv
import sys
from votemore import approved
from votefull import finish
from tasks import HERE


def remaining():
    planned={r for file in ("vote","multiclass") for r in (HERE/(file+".txt")).read_text().splitlines()
             if r.split()[1]=="clean"}
    with (HERE/"vote_screen.csv").open() as f:
        passed={" ".join([s["bank"],s["condition"],s["method"]]) for s in csv.DictReader(f)
                if s["condition"]=="clean" and s["trial"]=="True"}
    assert len(planned)==35 and planned<=passed
    done=set((HERE/"votemore.txt").read_text().splitlines())
    selected={line for line in approved() if line.replace(" cifar100n "," clean ") in planned}
    assert done<=selected
    yield from sorted(selected-done)


if __name__=="__main__":
    if len(sys.argv)==1:
        for row in remaining():print(row)
    else:finish(int(sys.argv[1]),"votelast")
