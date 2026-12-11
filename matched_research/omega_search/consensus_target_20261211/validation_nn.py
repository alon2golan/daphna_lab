"""Independent-outcome check for frozen ImageNet50 1NN galleries on eligible-excluded rows."""
import hashlib
import json
import numpy as np
from exploratory_nn import P, SRC, ROOT, BAL, ARM, REFS, BUDGETS, load_order, neighbors, save


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(8<<20),b""):
            h.update(block)
    return h.hexdigest()


def run():
    inputs=SRC/"inputs"
    bank=inputs/"bank"
    pins={
        inputs/"eligible.npy":"1177350899915a39aeb691ff6b823873f9dcd4ed9bfeaae149427eb245570f3e",
        inputs/"validation.npy":"0e6ef6df9cd7c9f1c61f7cc8c0c3364bffa4638d33f5b40d068f7dfba62293aa",
        bank/"train_features.npy":"a1721271472ba9b2731bf2261a2f10f4e6ee6ad089adc34402317bbac0c642ab",
        bank/"train_targets.npy":"0f84d22ef9392ca8bd1f1a85d2c08e2ec28d43352699912861fa9379016f0f36",
        SRC/"grid.py":"9f9aadcc4bad3338be8570129f73fcd0f6488072c34f87fd5106ac47040d3be8",
        P/"cifar100_herding_20261119/source/deep_al/vast_noisy/herding20261119/evaluate.py":"048aa776af50a9a8f2e04401d401ca22f341ef2a0b238cdb0570f188b75b90dc",
        BAL.parent/"geometry.py":"d9956ac65417a784f8fd72c1ab57b4a5fe3670fc99bbe6d184737e1fa4e0fd57"}
    for p,h in pins.items():assert digest(p)==h,p
    eligible=np.load(inputs/"eligible.npy")
    val=np.load(inputs/"validation.npy")
    x=np.load(bank/"train_features.npy",mmap_mode="r")
    labels=np.load(bank/"train_targets.npy")
    np.testing.assert_array_equal(labels,np.load(inputs/"clean.npy"))
    np.testing.assert_array_equal(np.sort(np.r_[eligible,val]),np.arange(len(x)))
    assert len(val)==6427 and not np.intersect1d(eligible,val).size
    paths={ARM:ROOT/"orders"/(ARM+".npz"),"pc_calibrated":BAL/"orders/pc_calibrated.npz",
           **{m:SRC/"orders/clean"/(m+".npz") for m in REFS}}
    all_refs=(*REFS,"pc_calibrated")
    orders={m:load_order(p,eligible) for m,p in paths.items()}
    np.testing.assert_array_equal(orders["probcover"],orders["pc_calibrated"])
    for m,order in orders.items():
        assert not np.intersect1d(val,order).size
        if m in REFS:
            with np.load(paths[m]) as data:
                np.testing.assert_array_equal(labels[order],data["known"][:1400])
    truth=labels[val]; unique,counts=np.unique(truth,return_counts=True)
    np.testing.assert_array_equal(unique,np.arange(50))
    correct={m:(labels[neighbors(x,x[val],order)]==truth) for m,order in orders.items() if m!="pc_calibrated"}
    correct["pc_calibrated"]=correct["probcover"]
    draws=2000; rng=np.random.default_rng(0)
    w=np.empty((draws,len(truth)),dtype=np.float32)
    for c,n in zip(unique,counts):
        w[:,truth==c]=rng.multinomial(n,np.full(n,1/n),size=draws)
    rows=[]; summ=[]; bounds=[]
    for mode,weight in (("overall",np.full(len(val),100/len(val))),("macro",100/(50*counts[truth]))):
        acc={m:mat@weight for m,mat in correct.items()}
        reps={m:(w*weight[np.newaxis,:].astype(np.float32))@mat.T.astype(np.float32) for m,mat in correct.items()}
        for ref in (*all_refs,"best_reference"):
            reference=np.maximum.reduce([acc[m] for m in all_refs]) if ref=="best_reference" else acc[ref]
            br=np.maximum.reduce([reps[m] for m in all_refs]) if ref=="best_reference" else reps[ref]
            delta=acc[ARM]-reference; brdelta=reps[ARM]-br
            lo,hi=np.quantile(brdelta.mean(axis=1),[.025,.975])
            summ.append(dict(metric=mode,reference=ref,test_count=len(val),budget_count=len(BUDGETS),
                             wins=int((delta>1e-8).sum()),mean_delta=delta.mean(),ci_low=lo,ci_high=hi))
            for i,b in enumerate(BUDGETS):
                strongest=max(all_refs,key=lambda m:acc[m][i]) if ref=="best_reference" else ref
                lo,hi=np.quantile(brdelta[:,i],[.025,.975])
                rows.append(dict(metric=mode,budget=b,reference=ref,strongest=strongest,accuracy=acc[ARM][i],
                                 reference_accuracy=reference[i],delta=delta[i],ci_low=lo,ci_high=hi))
    save("validation_nn",rows);save("validation_summary",summ)
    (ROOT/"validation_audit.json").write_text(json.dumps(dict(
        eligible=len(eligible),held_out=len(val),classes=unique.tolist(),class_counts=counts.tolist(),
        gallery_overlap=0,budget_count=len(BUDGETS),source_and_input_sha256={str(p):h for p,h in pins.items()},
        order_sha256={m:digest(p) for m,p in paths.items()},draws=draws,seed=0,
        calibrated_probcover_identical=True),indent=2)+"\n")


if __name__=="__main__":
    run()
