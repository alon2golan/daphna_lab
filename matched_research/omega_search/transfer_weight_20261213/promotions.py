"""Freeze a second-stage manifest only when the whole matching screen is present."""
import csv
from tasks import HERE,GRID


def manifest(group):
    experiment={"rivalfull":"rivals","commmax":"committee","commfull":"committee","quadfull":"quadratic"}[group]
    tasks=[r for r in (HERE/(experiment+".txt")).read_text().splitlines()
           if experiment!="committee" or r.endswith("_max")== (group=="commmax")]
    with (HERE/"vote_screen.csv").open() as f:
        results={" ".join((row["bank"],row["condition"],row["method"])):row for row in csv.DictReader(f)}
    assert set(tasks)<=results.keys(),set(tasks)-results.keys()
    for key in tasks:
        b,c,m=key.split()
        if results[b+" clean "+m]["advance"]=="True":
            yield key


def run(group):
    import sys
    if len(sys.argv)==1:
        for row in manifest(group):print(row)
    else:
        from votefull import finish
        finish(int(sys.argv[1]),group)


def verify(complete=False):
    suites=("votefull","votemore","votelast","oppfull","oppmore","rivalfull","commmax","commfull","quadfull")
    chosen=[r for name in suites if (HERE/(name+".txt")).exists()
            for r in (HERE/(name+".txt")).read_text().splitlines()]
    assert len(set(chosen))==len(chosen)
    with (HERE/"vote_screen.csv").open() as f:
        results={" ".join((row["bank"],row["condition"],row["method"])):row
                 for row in csv.DictReader(f) if row["trial"]=="True"}
    required={key for key in results if results[key.replace(" cifar100n "," clean ")]["advance"]=="True"}
    assert set(chosen)<=required
    if complete:
        from vote_report import TASKS
        assert len(results)==len(TASKS) and required==set(chosen)
        for key,item in results.items():
            assert int(item["measured"])==(len(GRID) if key in required else 4),key
    print(len(results),"screened,",len(chosen),"selected,",sum(results[k]["measured"]=="14" for k in chosen),"completed")


if __name__=="__main__":
    import sys
    verify("--complete" in sys.argv)
