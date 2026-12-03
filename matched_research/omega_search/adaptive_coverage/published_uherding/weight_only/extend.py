"""Print exactly the native trajectories promoted by the frozen five-budget rule."""
import csv

from intervention import SUPPORT, UNIT
from study import FIVE, ROOT, release, worker


def main():
    plan=worker.checked_plan(ROOT)
    arms={}
    for file in (ROOT/"accuracy.csv",release.ROOT/"accuracy.csv"):
        with file.open() as handle:
            for r in csv.DictReader(handle):
                b=int(r["budget"])
                if b not in FIVE:
                    continue
                c,m=r["condition"],r["method"]
                if int(r["seed"])!=0 or r["annotation_sha256"]!=plan["noises"][c]["observed_sha256"]:
                    raise ValueError("Promotion rows do not share the original seed and annotation vector")
                key=(c,m,b)
                if key in arms:
                    raise ValueError("Duplicate checkpoint for promotion")
                arms[key]=float(r["mlp"])
    if len(arms)!=150:
        raise ValueError("All 150 prespecified native arm cells are required for promotion")
    passed=set()
    for c in plan["noises"]:
        good=True
        for ref in (release.METHOD,UNIT):
            deltas=[round(arms[c,SUPPORT,b]-arms[c,ref,b],7) for b in FIVE]
            good &= sum(deltas)/len(deltas)>=.5-1e-10 and sum(x>0 for x in deltas)>=4
        if good:
            passed.add(c)
    families=[{f"{family}{rate}" for rate in (20,30,40,50)} for family in ("sym","asym")]
    synthetic=set.union(*families)
    if "clean" in passed and len(passed&synthetic)>=6:
        # Broad success promotes the prespecified entire clean+synthetic scope.
        promoted={"clean",*synthetic}
    else:
        promoted=set.union(set(),*(family for family in families if family<=passed))
    # The lab requires the fixed human annotations paired with every CIFAR-100
    # evaluation. Include its full curve as context whenever another scope advances.
    paired_human=bool(promoted)
    evaluate=promoted|({"cifar100n"} if paired_human else set())
    indices=[i for i,t in enumerate(plan["tasks"]) if t["condition"] in evaluate]
    worker.write(ROOT/"extension_decision.json",dict(passes=sorted(passed),promoted=sorted(promoted),
                                                           fixed_human_paired=paired_human,task_indices=indices))
    print(",".join(map(str,indices)))


if __name__=="__main__":
    main()
