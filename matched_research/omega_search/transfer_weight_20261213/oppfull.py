"""Complete eligible Gaussian screens, then the remaining opportunity jobs."""
import csv
import sys
from tasks import HERE
from opportunity import jobs
from votefull import finish


def promote(group):
    manifest={" ".join(row) for row in jobs() if row[2].endswith("_max")== (group=="oppfull")}
    with (HERE/"vote_screen.csv").open() as f:
        screens={" ".join((x["bank"],x["condition"],x["method"])):x for x in csv.DictReader(f)}
    assert manifest<=screens.keys()
    for key in sorted(manifest):
        if screens[key]["advance"]=="True":yield key


def main(group):
    if len(sys.argv)==1:
        for row in promote(group):print(row)
    else:finish(int(sys.argv[1]),group)


if __name__=="__main__":main("oppfull")
