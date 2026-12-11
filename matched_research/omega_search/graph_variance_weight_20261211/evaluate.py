"""Apply the unchanged 300-epoch archive classifier and raw cosine 1NN to fixed orders."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parent
P=ROOT.parent
BANKS=("byol","simclr","imagenet50")
METHODS=("spectral_max","spectral_pc","spectral_direct")
CASES=("clean","sym20","sym30","sym40","sym50","asym20","asym30","asym40","asym50","cifar100n")
BUDGETS=tuple(range(100,1401,100))
CHECK=(100,400,800,1400)
sys.path.insert(0,str(P/"prototype_maxherding_20261211"))
from maxhead import membership,t,write_csv

# Same bank reader and full official CIFAR100N alignment check; expose all archived noise vectors.
t.CASES=CASES


def cases(bank):
    return CASES[:-1] if bank=="imagenet50" else CASES


def path_for(bank,method):
    if method in METHODS:
        return ROOT/bank/"orders"/f"{method}.npz"
    return P/"prototype_maxherding_20261211/confirmation/2026121201"/bank/"orders/sym20"/f"{method}.npz"


def geometry_order(bank,method,eligible):
    src=path_for(bank,method)
    with np.load(src,allow_pickle=False) as h:
        order=h["local"];rows=h["rows"]
    assert len(order)==1400 and len(np.unique(order))==1400 and order.min()>=0 and order.max()<len(eligible)
    np.testing.assert_array_equal(eligible[order],rows)
    if method not in METHODS:
        old=t.read(P/"prototype_maxherding_20261211/confirmation/2026121201"/bank/"manifest.json")
        assert hashlib.sha256(rows.astype("<i8").tobytes()).hexdigest()==old["orders"][method]
    return order,rows


def setup(bank,candidates):
    from exploratory_nn import neighbors
    run,src,view,eligible,ann,observed,truth=t.archive(bank)
    actual=cases(bank)
    assert set(ann)==set(actual)
    folder=ROOT/bank;folder.mkdir(parents=True,exist_ok=True)
    x=np.load(view/"train_features.npy",mmap_mode="r");test=np.load(view/"test_features.npy",mmap_mode="r")
    if candidates:
        methods=METHODS
    else:
        methods=("maxherding","probcover","pc_calibrated","typiclust")
        audit=dict(bank=bank,eligible_count=len(eligible),test_count=len(truth),eligible_sha256=t.sha(src/"inputs/eligible.npy"),
            test_targets_sha256=t.sha(view/"test_targets.npy"),test_features_sha256=t.sha(view/"test_features.npy"),
            feature_sha256=t.sha(view/"train_features.npy"),source=str(src),annotations={c:(str(f),h) for c,(f,h) in ann.items()})
        (folder/"evaluation_manifest.json").write_text(json.dumps(audit,indent=2)+"\n")
    records=[]
    for m in methods:
        order,rows=geometry_order(bank,m,eligible)
        nn=neighbors(x,test,order)
        assert nn.shape==(14,len(truth))
        for c in actual:
            y=observed[c];known=y[order]
            dest=folder/"evaluation"/"orders"/c; dest.mkdir(exist_ok=True,parents=True)
            np.savez_compressed(dest/f"{m}.npz",local=order,rows=rows,known=known)
            kept=folder/"evaluation"/"one_nn_predictions"/c
            kept.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(kept/f"{m}.npz",predictions=y[nn].astype(np.int16),budgets=BUDGETS)
            for step,b in enumerate(BUDGETS):
                pred=y[nn[step]]
                records.append(dict(bank=bank,method=m,condition=c,budget=b,seed=0,annotation_sha256=ann[c][1],
                    membership_key=membership(rows[:b],known[:b]),one_nn=100*np.mean(pred==truth),test_count=len(truth)))
    write_csv(folder/("candidate_nn.csv" if candidates else "reference_nn.csv"),records)
    print(bank,len(records),"paired 1NN cells",flush=True)


def partial_image_npc(run,src,c,m,eligible,observations):
    folder=run/c/m
    cli=t.read(folder/"config_record.json")["cli"]
    for flag,value in (("--al",m),("--lnl","aum"),("--max_epoch","500")):
        assert cli[cli.index(flag)+1]==value
    path=src/"orders"/c/(m+".partial.npz")
    with np.load(path) as saved:
        expected_rows=saved["rows"];expected_known=saved["known"]
    assert len(expected_rows)>=max(BUDGETS)
    result={};before=np.empty(0,dtype=int)
    for b in BUDGETS:
        fit=folder/"fits"/f"{b:05d}";record=t.read(fit/"baseline_result.json")
        inputs=fit/"fit_inputs.npz";assert record["budget"]==b and t.sha(inputs)==record["fit_inputs_sha256"]
        with np.load(inputs) as data:
            ix,y,keep=data["acquired_indices"],data["observed_labels"],data["base_keep"]
        assert len(np.unique(ix))==b and keep.dtype==bool and keep.sum()==record["kept"] and keep.any()
        np.testing.assert_array_equal(before,ix[:-100]);before=ix.copy()
        np.testing.assert_array_equal(eligible[ix],expected_rows[:b]);np.testing.assert_array_equal(y,expected_known[:b])
        np.testing.assert_array_equal(y,observations[ix])
        assert len(record["fitted_model_sha256"])==len(record["prediction_sha256"])==64
        result[b]=(ix[keep],y[keep],record,None)
    return result


def npc(bank):
    run,src,view,eligible,ann,observed,truth=t.archive(bank)
    actual=cases(bank);folder=ROOT/bank
    x=np.load(view/"train_features.npy",mmap_mode="r");test=np.load(view/"test_features.npy",mmap_mode="r")
    native=[]
    frozen=t.original(False);unit_train,unit_test=(frozen["unit"](v) for v in (x,test))
    for c in actual:
        for m in ("npc","weighted_npc"):
            provenance="complete original 500-epoch NPC archive"
            if bank=="imagenet50" and not (run/c/m/"summary.json").exists():
                histories=partial_image_npc(run,src,c,m,eligible,observed[c])
                provenance="original per-budget fits and independently archived partial purchase order"
            else:
                histories=t.historical(run,src,bank,c,m,eligible,observed[c],ann[c][1])
            for b,(ids,ys,rec,arch_nn) in histories.items():
                assert np.isfinite(rec["accuracy"]) and rec["kept"]==len(ys)
                nn=100*np.mean(frozen["classify"](unit_test,unit_train[ids],ys)==truth)
                if arch_nn is not None:np.testing.assert_allclose(arch_nn,nn,atol=.02001,rtol=0)
                native.append(dict(bank=bank,method=m+"_original",condition=c,budget=b,seed=0,
                    annotation_sha256=ann[c][1],mlp=rec["accuracy"],one_nn=nn,fit_sha256=rec["fit_inputs_sha256"],provenance=provenance))
    write_csv(folder/"npc_native.csv",native)


def fit(bank,m,c,scope):
    # The original evaluator imports its own selector.py. This study's acquisition
    # module has the same basename; the evaluator never imports a local selector.
    sys.path[:] = [entry for entry in sys.path if Path(entry or ".").resolve()!=ROOT]
    import grid
    from native import worker
    from snapshot_io import use_copied_inputs
    root=ROOT/bank/"evaluation"
    audit=t.read(ROOT/bank/"evaluation_manifest.json");src=Path(audit["source"])
    fromfile,sha=audit["annotations"][c];noise=Path(fromfile)
    assert t.sha(noise)==sha and t.sha(src/"inputs/eligible.npy")==audit["eligible_sha256"]
    elig=np.load(src/"inputs/eligible.npy")
    with np.load(root/"orders"/c/f"{m}.npz") as h:
        rows=h["rows"];known=h["known"];np.testing.assert_array_equal(elig[h["local"]],rows)
    np.testing.assert_array_equal(np.load(noise)[rows],known)
    assert len(np.unique(rows))==len(rows)==1400
    reuse={}
    with (ROOT/"archive_native.csv").open() as f:
        for r in csv.DictReader(f):
            if r["bank"]==bank and r["condition"]==c and r["annotation_sha256"]==sha and r["membership_key"]:
                reuse[r["membership_key"]]=r
    output=ROOT/bank/"native"/f"{c}_{m}.csv";output.parent.mkdir(parents=True,exist_ok=True)
    done={int(r["budget"]):r for r in csv.DictReader(output.open())} if output.exists() else {}
    if bank=="imagenet50":
        assert t.sha(Path(grid.__file__))=="9f9aadcc4bad3338be8570129f73fcd0f6488072c34f87fd5106ac47040d3be8"
        source=Path(grid.__file__).read_text();check="assert len(rows) == 2000 or";assert source.count(check)==1
        save_line="pred = worker.evaluate.logits(model, unit_test).argmax(axis=1)"
        assert source.count(save_line)==1
        source=source.replace(check,"assert len(rows) == 1400 or").replace(save_line,save_line+"\n                    np.save(cache.with_suffix('.predictions.npy'),pred)")
        ns=dict(grid.__dict__);exec(compile(source,grid.__file__,"exec"),ns)
        ns.update(ROOT=root,task=lambda i:(c,m))
    else:
        plan=worker.checked_plan(src);use_copied_inputs(worker.evaluate.inputs)
        arrays,original,cfg=worker.load_data(src,plan);np.testing.assert_array_equal(original,elig)
        assert cfg.OPTIM.MAX_EPOCH==300 and cfg.RNG_SEED==0
        inp=root/"inputs"
        try:inp.symlink_to(src/"inputs",target_is_directory=True)
        except FileExistsError:pass
        assert inp.resolve()==(src/"inputs").resolve()
        desc=plan["noises"][c];assert desc["observed_sha256"]==sha
        task=dict(id=f"{c}_{m}",condition=c,method=m,noise_type=desc["type"],noise_rate=desc["requested_rate"])
    for b in (CHECK if scope=="screen" else (*CHECK,*[v for v in BUDGETS if v not in CHECK])):
        key=membership(rows[:b],known[:b])
        if b in done:
            assert done[b]["membership_key"]==key and done[b]["annotation_sha256"]==sha
            continue
        if key in reuse:
            item=reuse[key];assert int(item["budget"])==b and int(item["seed"])==0
            mlp=float(item["mlp"]);origin="exact archived native membership"
        elif bank=="imagenet50":
            ns["BUDGETS"]=(b,);ns["fit"](0)
            result=next(csv.DictReader((root/"trajectories"/f"{c}_{m}"/"accuracy.csv").open()))
            assert result["membership_key"]==key and result["annotation_sha256"]==sha
            mlp=float(result["mlp"]);origin="native 300-epoch"
        else:
            with worker.lock(root/"fit_locks"/(key+".lock")):
                result=worker.evaluate.checkpoint(root,root/"trajectories"/f"{c}_{m}"/f"budget_{b:04d}",
                    plan,task,arrays,rows[:b],known[:b],elig[~np.isin(elig,rows[:b])],{})
            assert result["membership_key"]==key and result["full_test_count"]==audit["test_count"]
            mlp=float(result["classifier_accuracy_percent"]);origin="native 300-epoch"
        done[b]=dict(bank=bank,method=m,condition=c,budget=b,seed=0,annotation_sha256=sha,
            membership_key=key,mlp=mlp,test_count=audit["test_count"],provenance=origin)
        write_csv(output,[done[k] for k in sorted(done)])
    print(bank,m,c,scope,len(done),"checkpoints",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage");p.add_argument("bank");p.add_argument("index",nargs="?",type=int)
    p.add_argument("method",nargs="?");args=p.parse_args();bank=args.bank
    if args.stage in ("references","candidates"):
        setup(bank,args.stage=="candidates")
    elif args.stage=="npc":
        npc(bank)
    elif args.stage=="backfill":
        tasks=[(b,m,c) for b in BANKS for m in ("pc_calibrated","typiclust") for c in CASES[5:9]
            if (m=="pc_calibrated" and b!="imagenet50") or (m=="typiclust" and b!="byol")]
        b,m,c=tasks[args.index];fit(b,m,c,"full")
    elif args.stage=="screen":
        tasks=[(m,c) for m in METHODS for c in cases(bank)]
        m,c=tasks[args.index];fit(bank,m,c,"screen")
    elif args.stage=="full":
        fit(bank,args.method,cases(bank)[args.index],"full")
    else:raise ValueError(args.stage)
