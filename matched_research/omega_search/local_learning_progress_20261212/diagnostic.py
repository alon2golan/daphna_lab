import csv
from pathlib import Path
import sys

import numpy as np
from progress import check, evidence, project

HERE = Path(__file__).resolve().parent
LIB = HERE.parent
CASES = ("clean", "sym20", "sym30", "sym40", "sym50", "asym20", "asym30", "asym40", "asym50", "cifar100n")


def inputs(bank):
    if bank == "fresh_simclr":
        sys.path.insert(0,str(LIB/"prototype_jackknife_20261212"))
        from orders import DATA, checked_inputs
        rows, cases = checked_inputs()
        kernel = np.load(DATA/"kernel.npy", mmap_mode="r")
        orders = {m: np.load(DATA/"orders"/(m+".npy")) for m in ("maxherding","probcover")}
        return kernel, rows, orders, cases
    sys.path.insert(0,str(LIB/"prototype_maxherding_20261211"))
    from maxhead import t
    sys.path.insert(0,str(LIB/"provisional_agreement_20261212"))
    from acquire import raw_inputs
    t.CASES=CASES
    _,src,_,rows,annotation,observed,_=t.archive(bank)
    kernel,_,eligible,maxref,pcref,meta=raw_inputs(bank)
    np.testing.assert_array_equal(rows,eligible)
    assert meta["eligible_sha256"]==t.sha(src/"inputs/eligible.npy")
    return kernel, rows, {"maxherding":maxref,"probcover":pcref}, {
        case:(0,annotation[case][1],observed[case]) for case in observed}


def run(bank):
    check()
    kernel, eligible, parents, cases = inputs(bank)
    results = []
    for parent, ids in parents.items():
        ids=np.asarray(ids[:1400])
        assert len(ids)==len(np.unique(ids))==1400
        mat=kernel[np.ix_(ids,ids)]
        for condition,(draw,digest,labels) in cases.items():
            y=labels[ids]
            for b in range(100,1201,100):
                validation=slice(b+100,b+200)
                known=y[:b]
                v=evidence(mat[:b,:b],known)
                evaluation=mat[validation,:b]
                early=known[evaluation.argmax(1)]
                late=y[mat[validation,:b+100].argmax(1)]
                true=y[validation]
                change=(true==late).astype(int)-(true==early).astype(int)
                shuffle=np.random.default_rng(np.random.SeedSequence([20261212,b])).permutation(b)
                for method,stats in (("progress",v),("location_permutation",v[shuffle])):
                    weight=project(evaluation,stats)
                    ranked=np.lexsort((eligible[ids[validation]],weight))
                    lo,hi=ranked[:25],ranked[-25:]
                    results.append(dict(bank=bank,parent=parent,condition=condition,draw=draw,seed=0,
                        budget=b,annotation_sha256=digest,method=method,tested=len(change),
                        low_gain_pp=100*change[lo].mean(),high_gain_pp=100*change[hi].mean(),
                        uplift_pp=100*(change[hi].mean()-change[lo].mean()),
                        changed=int((early!=late).sum()),corrected=int((change>0).sum()),
                        lost=int((change<0).sum()),min_weight=weight.min(),max_weight=weight.max()))
    target=HERE/(bank+".csv")
    temp=target.with_suffix(".pending")
    with temp.open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(results[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    temp.replace(target)
    print(bank,len(results),"disjoint future-batch comparisons",flush=True)


if __name__=="__main__":
    run(sys.argv[1])
