"""ImageNet50 exploratory 1NN: 14 fixed budgets, clean paired bootstrap, aggregate export."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
from curve_readout import unit, BUDGETS

P=Path("/cs/labs/daphna/tomn/projects")
SRC=P/"imagenet50_covsplit_20261208"
ROOT=P/"covherding_consensus_target_20261211/imagenet50"
BAL=P/"covherding_balanced_coverage_20261211/imagenet50"
ARM="consensus_target"
REFS=("maxherding","probcover","uherding")
CONDS=("clean","sym20","sym30","sym40","sym50")


def load_order(path,eligible):
    with np.load(path) as f:
        local=f["local"][:1400]
        rows=f["rows"][:1400]
        np.testing.assert_array_equal(eligible[local],rows)
    assert len(np.unique(rows))==len(rows)==1400
    return rows


def save(name, rows):
    path=ROOT/(name+".csv")
    tmp=path.with_suffix(".pending")
    with tmp.open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader();w.writerows(rows)
    tmp.replace(path)


def neighbors(x,test,order):
    normalized=unit(x[order])
    result=np.empty((14,len(test)),dtype=np.int64)
    for lo in range(0,len(test),512):
        z=unit(test[lo:lo+512])
        sim=normalized@z.T
        col=np.arange(len(z))
        best=np.full(len(z),-np.inf)
        ids=np.zeros(len(z),dtype=int)
        for step,b in enumerate(BUDGETS):
            block=sim[b-100:b]
            nearest=block.argmax(axis=0)
            score=block[nearest,col]
            change=score>best
            best[change]=score[change]
            ids[change]=order[b-100+nearest[change]]
            result[step,lo:lo+len(z)]=ids
    return result


def bootstrap(correct,truth):
    # Sample images with replacement separately inside each fixed true class.
    # Common draws are shared across methods and budgets before computing comparisons.
    n=len(truth); draws=2000; rng=np.random.default_rng(0)
    weights=np.empty((draws,n),np.float32)
    for c in np.unique(truth):
        ix=np.flatnonzero(truth==c)
        weights[:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=draws)
    matrices={m:(weights@v.T.astype(np.float32))*(100/n) for m,v in correct.items()}
    results=[]
    for m in (*REFS,"best_reference"):
        acc=np.maximum.reduce([matrices[r] for r in REFS]) if m=="best_reference" else matrices[m]
        gains=matrices[ARM]-acc
        for b,series in [("mean_14",gains.mean(axis=1)), *[(str(b),gains[:,i]) for i,b in enumerate(BUDGETS)]]:
            lo,hi=np.quantile(series,[.025,.975])
            results.append(dict(condition="clean",reference=m,budget=b,low_pp=float(lo),high_pp=float(hi),replicates=draws,seed=0))
    return results


def run():
    bank=SRC/"inputs/bank"
    x=np.load(bank/"train_features.npy",mmap_mode="r")
    test=np.load(bank/"test_features.npy",mmap_mode="r")
    truth=np.load(bank/"test_targets.npy")
    assert len(truth)==2500 and len(np.unique(truth))==50
    eligible=np.load(SRC/"inputs/eligible.npy")
    np.testing.assert_array_equal(eligible,np.load(BAL/"eligible.npy"))
    hashes=json.loads((SRC/"inputs/annotation_hashes.json").read_text())
    orders={ARM:load_order(ROOT/"orders"/(ARM+".npz"),eligible)}
    stable={}
    for m in ("maxherding","probcover"):
        orders[m]=load_order(SRC/"orders/clean"/(m+".npz"),eligible)
    np.testing.assert_array_equal(orders["probcover"],load_order(BAL/"orders/pc_calibrated.npz",eligible))
    for m in (ARM,"maxherding","probcover"):
        stable[m]=neighbors(x,test,orders[m])
    rows=[]; clean_gap={}
    for c in CONDS:
        label_path=SRC/"inputs"/(c+".npy")
        assert hashlib.sha256(label_path.read_bytes()).hexdigest()==hashes[c]
        labels=np.load(label_path)
        for m in ("maxherding","probcover"):
            np.testing.assert_array_equal(orders[m],load_order(SRC/"orders"/c/(m+".npz"),eligible))
        readouts=dict(stable,uherding=neighbors(x,test,load_order(SRC/"orders"/c/"uherding.npz",eligible)))
        correct={m:labels[ix]==truth for m,ix in readouts.items()}
        acc={m:v.mean(axis=1)*100 for m,v in correct.items()}
        if c=="clean":
            save("exploratory_clean_bootstrap",bootstrap(correct,truth))
        for m in REFS:
            with (SRC/"trajectories"/f"{c}_{m}"/"accuracy.csv").open() as f:
                archived={int(r["budget"]):float(r["one_nn"]) for r in csv.DictReader(f)}
            np.testing.assert_allclose(acc[m],[archived[int(b)] for b in BUDGETS],atol=1.e-8)
        for i,b in enumerate(BUDGETS):
            for m in (*REFS,"best_reference"):
                best=max(REFS,key=lambda r:acc[r][i]) if m=="best_reference" else m
                gain=float(acc[ARM][i]-acc[best][i])
                expected=""
                if m in ("maxherding","probcover"):
                    if c=="clean":clean_gap[m,int(b)]=gain
                    else:
                        p=int(c[3:])/100
                        expected=(1-p-p/49)*clean_gap[m,int(b)]
                rows.append(dict(bank="imagenet50",condition=c,budget=b,seed=0,reference=m,
                    selected_reference=best,one_nn=acc[ARM][i],reference_one_nn=acc[best][i],
                    one_nn_delta=gain,expected_symmetric_delta=expected,annotation_sha256=hashes[c]))
    save("exploratory_nn",rows)


if __name__=="__main__":
    run()
