"""Clean 1NN on both assessment splits with a matched released TypiClust order and NPC context."""
import argparse
import json
import numpy as np
from exploratory_nn import SRC, ROOT, BAL, ARM, REFS, BUDGETS, load_order, neighbors, save
from validation_nn import digest


def score(all_controls=False):
    inputs=SRC/"inputs"
    eligible=np.load(inputs/"eligible.npy")
    val=np.load(inputs/"validation.npy")
    bank=inputs/"bank"
    assert len(val)==6427 and not np.intersect1d(eligible,val).size
    original=json.loads((ROOT/"validation_audit.json").read_text())
    for p,h in original["source_and_input_sha256"].items():
        from pathlib import Path
        assert digest(Path(p))==h
    x=np.load(bank/"train_features.npy",mmap_mode="r")
    y=np.load(bank/"train_targets.npy")
    official_x=np.load(bank/"test_features.npy",mmap_mode="r")
    official_y=np.load(bank/"test_targets.npy")
    pins=json.loads((inputs/"bank_hashes.json").read_text())
    assert all(digest(bank/n)==h for n,h in pins.items())
    tproof=json.loads((ROOT/"typiclust_audit.json").read_text())
    assert digest(ROOT/"orders/released_typiclust.npz")==tproof["full_verified_order_sha256"]
    paths={ARM:ROOT/"orders"/(ARM+".npz"),"typiclust":ROOT/"orders/released_typiclust.npz",
           "pc_calibrated":BAL/"orders/pc_calibrated.npz",**{m:SRC/"orders/clean"/(m+".npz") for m in (*REFS,"npc")}}
    if all_controls:
        released = SRC.parent / "released_u_imagenet_20261211/order.npz"
        assert digest(released) == "971464cf63c938b2a57cd8f994d9beb1e9faf7fade7a831f28ce85d4c2b18898"
        paths.update(released_uherding=released, weighted_npc=SRC/"orders/clean/weighted_npc.npz")
        for path in (released, paths["weighted_npc"]):
            with np.load(path) as order:
                np.testing.assert_array_equal(order["known"][:1400],y[order["rows"][:1400]])
    orders={m:load_order(p,eligible) for m,p in paths.items()}
    for m,p in paths.items():
        if m in original["order_sha256"]:
            assert digest(p)==original["order_sha256"][m]
    np.testing.assert_array_equal(orders["pc_calibrated"],orders["probcover"])
    assert all(not np.intersect1d(ids,val).size for ids in orders.values())
    # Report the recorded original NPC/AUM-filtered classifier separately.
    npc=SRC/"npc_reference/clean/npc"
    official=json.loads((npc/"summary.json").read_text())
    npc_rows=[]
    for record in official[:14]:
        b=record["budget"]
        d=npc/"fits"/f"{b:05d}"
        assert digest(d/"fit_inputs.npz")==record["fit_inputs_sha256"] and json.loads((d/"baseline_result.json").read_text())==record
        with np.load(d/"fit_inputs.npz",allow_pickle=True) as a:
            np.testing.assert_array_equal(orders["npc"][:b],eligible[a["acquired_indices"]])
            np.testing.assert_array_equal(y[orders["npc"][:b]],a["observed_labels"])
            assert int(a["base_keep"].sum())==record["kept"]
        npc_rows.append(dict(split="official_test",budget=b,kept=record["kept"],accuracy=record["accuracy"],
                             classifier="original NPC AUM-filtered linear classifier",fit_inputs_sha256=record["fit_inputs_sha256"]))
    save("npc_original_head",npc_rows)
    results=[]; summaries=[]
    prior=(*REFS,"pc_calibrated","typiclust")
    refs = {m:(m,) for m in (*prior,"npc")}
    refs.update(best_with_typiclust=prior, best_with_typiclust_and_npc=(*prior,"npc"))
    if all_controls:
        refs.update(released_uherding=("released_uherding",), weighted_npc=("weighted_npc",),
                    best_all_published=(*prior,"npc","weighted_npc","released_uherding"))
    for split,data,truth in (("official_test",official_x,official_y),("held_out_train",x[val],y[val])):
        readouts={m: y[neighbors(x,data,order)]==truth for m,order in orders.items() if m!="pc_calibrated"}
        readouts["pc_calibrated"]=readouts["probcover"]
        classes,counts=np.unique(truth,return_counts=True)
        np.testing.assert_array_equal(classes,np.arange(50))
        rng=np.random.default_rng(0); ns=len(truth)
        w=np.empty((2000,ns),np.float32)
        for c,n in zip(classes,counts):
            w[:,truth==c]=rng.multinomial(n,np.full(n,1/n),size=2000)
        for metric,weights in (("overall",np.full(ns,100/ns)),("macro",100/(50*counts[truth]))):
            accur={m:a@weights for m,a in readouts.items()}
            bootstrap={m:(w*weights[np.newaxis,:].astype(np.float32))@a.T.astype(np.float32) for m,a in readouts.items()}
            for ref, re in refs.items():
                winner=[max(re,key=lambda m:accur[m][i]) for i in range(14)]
                best=np.maximum.reduce([accur[m] for m in re])
                gain=accur[ARM]-best
                sampled=bootstrap[ARM]-np.maximum.reduce([bootstrap[m] for m in re])
                lo,hi=np.quantile(sampled.mean(axis=1),[.025,.975])
                summaries.append(dict(split=split,metric=metric,reference=ref,win_count=int((gain>1e-8).sum()),
                    ties=int((np.abs(gain)<=1e-8).sum()),budgets=14,mean_gain=gain.mean(),ci_low=lo,ci_high=hi))
                for i,b in enumerate(BUDGETS):
                    results.append(dict(split=split,metric=metric,budget=b,reference=ref,winner=winner[i],
                        candidate=accur[ARM][i],reference_accuracy=best[i],gain=gain[i]))
    prefix = "paper_all" if all_controls else "paper"
    save(prefix+"_nn",results)
    save(prefix+"_summary",summaries)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--all-controls", action="store_true")
    score(parser.parse_args().all_controls)
