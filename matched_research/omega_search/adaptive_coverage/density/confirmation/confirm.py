"""Independent native evaluation heads and annotation draws for frozen sqrt-degree."""
import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import density
from density import worker
from deep_al.vast_noisy.noise import generate_noise
from selector import Continuation
from snapshot_io import use_copied_inputs
from weights import target_weights

STUDY = density.P/"cifar100_radius_confirmation_20261203"
STOCK = density.P/"cifar100_herding_20261119/study"
FRESH = density.SPARSE/"fresh_symmetric_45000"
ASYM40 = density.P/"cifar100_asym40_confirmation_20261202"
HEADS = (101,202)
DRAWS = (20261215,20261216)
ASYM40_DRAWS = (20261231,20270101)
ARMS = ("sqrt_radius_degree","maxherding","uherding","bootstrap")
BUDGETS = (400,800,1200,1600,2000)
TASKS = [(rep,c,m) for rep in range(2) for c in density.CONDITIONS for m in ARMS]
digest = worker.a.manifests.file_hash


def prepare():
    original = worker.checked_plan(density.GRID)
    source = worker.source.read(density.GRID/"inputs/provenance.json")
    clean_path = Path(source["files"]["train.labels"])
    if digest(clean_path) != source["sha256"]["train.labels"]:
        raise ValueError("Changed training labels")
    clean = np.load(clean_path)
    np.testing.assert_array_equal(clean,np.load(density.HUMAN/"clean.npy"))
    if digest(density.HUMAN/"human.npy") != original["noises"]["cifar100n"]["observed_sha256"]:
        raise ValueError("Unmatched fixed human labels")
    if digest(density.HUMAN/"human.npy") != "fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319":
        raise ValueError("Unexpected human data source")
    groups = density.PUBLISHED/"inputs/superclasses.json"
    if digest(groups) != "cd0b84973042743f1719cccfb94939d784659737e2aa74f46e86e8bcf25886ce":
        raise ValueError("Changed CIFAR superclass map")
    dataset=SimpleNamespace(train_labels=clean,classes=100,dataset="cifar100")
    manifest = []
    for rep,head in enumerate(HEADS):
        root=STUDY/str(head)
        inputs=root/"inputs"
        inputs.mkdir(parents=True,exist_ok=True)
        for item in (density.GRID/"inputs").iterdir():
            dest=inputs/item.name
            if item.name!="config.yaml" and not dest.exists():
                dest.symlink_to(item.resolve(),target_is_directory=item.is_dir())
        text=(density.GRID/"inputs/config.yaml").read_text()
        old="RNG_SEED: 0\n"
        if text.count(old)!=1:
            raise ValueError("Unexpected scoring configuration")
        (inputs/"config.yaml").write_text(text.replace(old,f"RNG_SEED: {head}\n"))
        plan=dict(original,seed=head,head_seed=head,acquisition_seed=0,budgets=list(BUDGETS),methods=list(ARMS))
        plan["input_sha256"]=dict(original["input_sha256"],**{"config.yaml":digest(inputs/"config.yaml")})
        plan["noises"]={}
        tasks=[]
        for condition in density.CONDITIONS:
            noise=dict(original["noises"][condition])
            draw=None
            if condition not in ("cifar100n","clean"):
                draw=(ASYM40_DRAWS if condition=="asym40" else DRAWS)[rep]
                kind,rate=noise["type"],noise["requested_rate"]
                reproduced,t0,_,_=generate_noise(dataset,kind,rate,0,str(groups))
                np.testing.assert_array_equal(reproduced,np.load(noise["observed_path"]))
                observed,transition,info,_=generate_noise(dataset,kind,rate,draw,str(groups))
                np.testing.assert_array_equal(transition,t0)
                if condition in ("sym30","sym40","sym50"):
                    np.testing.assert_array_equal(observed,np.load(FRESH/str(draw)/f"{condition}_observed.npy"))
                elif condition=="asym40":
                    np.testing.assert_array_equal(observed,np.load(ASYM40/str(draw)/"observed.npy"))
                path=root/f"{condition}_observed.npy"
                if path.exists():
                    np.testing.assert_array_equal(np.load(path),observed)
                else:
                    np.save(path,observed)
                if digest(path)==noise["observed_sha256"]:
                    raise ValueError("Replication has the original observation vector")
                noise=dict(info,observed_path=str(path),observed_sha256=digest(path))
            noise.update(draw=draw)
            plan["noises"][condition]=noise
            manifest.append(dict(condition=condition,head_seed=head,noise_draw=draw,annotation_sha256=noise["observed_sha256"]))
            for arm in ARMS:
                tasks.append(dict(id=f"{condition}_{arm}",method=arm,condition=condition,noise_rate=noise["requested_rate"],noise_type=noise["type"]))
        plan.update(tasks=tasks,requested_evaluations=len(tasks)*len(BUDGETS))
        worker.write(root/"plan.json",plan)
    for c in density.CONDITIONS:
        vals={r["annotation_sha256"] for r in manifest if r["condition"]==c}
        if len(vals)!=(1 if c in ("cifar100n","clean") else 2):
            raise ValueError("Unexpected duplicate annotation vector")
    worker.write(STUDY/"manifest.json",manifest)


def archived(condition,arm,draw):
    if arm=="sqrt_radius_degree":
        return density.purchases(arm),None
    if arm=="maxherding":
        path=STOCK/"trajectories/clean_maxherding/selected_indices.npy"
        return np.load(path),None
    if condition in ("clean","cifar100n"):
        if arm=="uherding":
            home=STOCK if condition=="clean" else density.HUMAN.parent/"herding/reference"
        else:
            home=density.P/("cifar100_omega_bootstrap_20261129" if condition=="clean" else "cifar100_risk_native_20261129")
        path=home/"trajectories"/f"{condition}_{arm}"
    elif condition=="asym40":
        path=ASYM40/str(draw)/"trajectories"/f"{condition}_{arm}"
    elif condition in ("sym30","sym40","sym50") and arm=="bootstrap":
        path=FRESH/str(draw)/f"{condition}_{arm}"
        with (path/"metrics.csv").open() as f:
            keys={int(r["budget"]):r["membership_key"] for r in csv.DictReader(f)}
        return np.load(path/"order.npy"),keys
    else:
        return None,None
    with (path/"acquisitions.csv").open() as f:
        rows=np.array([int(r["row_index"]) for r in csv.DictReader(f)])
    keys={b:worker.source.read(path/f"budget_{b:04d}/metrics.json")["membership_key"] for b in BUDGETS}
    return rows,keys


def verify(rows, labels, eligible, oracle):
    if len(rows)!=2000 or len(np.unique(rows))!=2000 or not np.isin(rows,eligible).all():
        raise ValueError("Incomplete native purchase list")
    np.testing.assert_array_equal(rows[:100],eligible[np.load(density.SPARSE/"cache/first.npy")])
    np.testing.assert_array_equal(labels,oracle.query(rows))


def history(root,plan,task,eligible,arrays,folder):
    arm,c=task["method"],task["condition"]
    noise=plan["noises"][c]
    def oracle():
        return worker.AcquiredOracle(noise["observed_path"],eligible,noise["observed_sha256"])
    order_file=folder/"order.npz"
    if order_file.exists():
        with np.load(order_file) as saved:
            rows,labels=saved["rows"],saved["labels"]
        verify(rows,labels,eligible,oracle())
        return rows,labels
    pool=oracle()
    rows,keys=archived(c,arm,noise["draw"])
    if rows is None:
        state=Continuation(density.SPARSE/"cache")
        local=np.load(density.SPARSE/"cache/first.npy")
        labels=pool.query(eligible[local])
        if arm=="uherding":
            features=np.asarray(arrays["train.features"][eligible])
            normalized=worker.a.unit_features(features)
            cfg=worker.a.configuration(epochs=plan["epochs"])
            cfg.merge_from_file(str(STOCK/"inputs/config.yaml"))
            if cfg.RNG_SEED!=0:
                raise ValueError("Original U-Herding acquisition seed changed")
        else:
            matrix=worker.similarity(plan)
        while len(local)<2000:
            if arm=="uherding":
                weight,_=worker.evaluate.calibrated_margin(features,normalized,local,labels,cfg,
                                                           folder/f"calibration_{len(local):04d}")
            else:
                weight=target_weights(matrix,local,labels,"bootstrap")
            picked,_=state.query(weight)
            labels=np.r_[labels,pool.query(eligible[picked])]
            local=np.r_[local,picked]
        rows=eligible[local]
    else:
        labels=pool.query(rows)
        if keys:
            for b in BUDGETS:
                if worker.study.membership_key(rows[:b],labels[:b])!=keys[b]:
                    raise ValueError("Archived history used a different draw")
    verify(rows,labels,eligible,oracle())
    worker.study.save_npz(order_file,rows=rows,labels=labels)
    return rows,labels


def checkpoint_seed(model):
    return torch.load(model["checkpoint"], map_location="cpu", weights_only=True)["seed"]


def run(index):
    rep,c,arm=TASKS[index]
    root=STUDY/str(HEADS[rep])
    plan=worker.checked_plan(root)
    use_copied_inputs(worker.evaluate.inputs)
    task=next(t for t in plan["tasks"] if t["id"]==f"{c}_{arm}")
    snapshot=worker.evaluate.inputs.snapshot
    def marked_snapshot(*args):
        dest=snapshot(*args)
        report=worker.source.read(dest/"preparation.json")
        report.update(noise_seed=plan["noises"][c]["draw"],head_seed=HEADS[rep],acquisition_seed=0)
        worker.write(dest/"preparation.json",report)
        return dest
    worker.evaluate.inputs.snapshot=marked_snapshot
    arrays,eligible,cfg=worker.load_data(root,plan)
    if cfg.RNG_SEED!=HEADS[rep]:
        raise ValueError("New head RNG seed missing")
    folder=root/"trajectories"/task["id"]
    folder.mkdir(parents=True,exist_ok=True)
    with worker.lock(folder/"order.lock"):
        rows,labels=history(root,plan,task,eligible,arrays,folder)
    for b in BUDGETS:
        chosen=rows[:b]
        r=worker.evaluate.checkpoint(root,folder/f"budget_{b:04d}",plan,task,arrays,chosen,labels[:b],
                                     eligible[~np.isin(eligible,chosen)],{})
        model=worker.source.read(Path(r["classifier_result"]))
        if checkpoint_seed(model)!=HEADS[rep] or r["membership_key"]!=worker.study.membership_key(chosen,labels[:b]):
            raise ValueError("Unexpected training seed or fit membership")
        print(rep,c,arm,b,r["classifier_accuracy_percent"],flush=True)
    worker.write(folder/"complete.json",dict(head_seed=HEADS[rep],noise_draw=plan["noises"][c]["draw"],budgets=BUDGETS))


def precompute_orders(index):
    """Build fixed and bootstrap histories ahead of GPU evaluation."""
    rep,condition=divmod(index,len(density.CONDITIONS))
    condition=density.CONDITIONS[condition]
    root=STUDY/str(HEADS[rep])
    plan=worker.checked_plan(root)
    arrays,eligible,_=worker.load_data(root,plan)
    for arm in ARMS:
        task=next(t for t in plan["tasks"] if t["id"]==f"{condition}_{arm}")
        if arm=="uherding" and condition not in ("clean","cifar100n","asym40"):
            continue
        folder=root/"trajectories"/task["id"]
        folder.mkdir(parents=True,exist_ok=True)
        with worker.lock(folder/"order.lock"):
            history(root,plan,task,eligible,arrays,folder)
        print(HEADS[rep],task["id"],"history verified",flush=True)


def replay(rep):
    """Predict using each available order without waiting for a neural fit."""
    root=STUDY/str(HEADS[rep])
    plan=worker.checked_plan(root)
    arrays,eligible,_=worker.load_data(root,plan)
    test=worker.a.unit_features(arrays["test.features"])
    source=worker.source.read(root/"inputs/provenance.json")
    truth_path=Path(source["files"]["test.labels"])
    if digest(truth_path)!=source["sha256"]["test.labels"]:
        raise ValueError("Unexpected test label provenance")
    truth=np.load(truth_path)
    nearest_by_order={}
    output=[]
    for task in plan["tasks"]:
        path=root/"trajectories"/task["id"]/"order.npz"
        if not path.exists():
            continue
        with np.load(path) as h:
            rows,labels=h["rows"],h["labels"]
        noise=plan["noises"][task["condition"]]
        verify(rows,labels,eligible,worker.AcquiredOracle(noise["observed_path"],eligible,noise["observed_sha256"]))
        # A geometric order may serve all ten annotations. The nearest index
        # depends exclusively on the feature rows and their purchase order.
        key=rows.tobytes()
        if key not in nearest_by_order:
            bank=worker.a.unit_features(arrays["train.features"][rows])
            nearest_by_order[key]={b:worker.evaluate.one_nn(bank[:b],np.arange(b),test,device="cpu")[1] for b in BUDGETS}
        for b,indices in nearest_by_order[key].items():
            output.append(dict(seed=HEADS[rep],replicate=rep+1,condition=task["condition"],method=task["method"],
                               noise_draw=noise["draw"],budget=b,annotation_sha256=noise["observed_sha256"],
                               membership_key=worker.study.membership_key(rows[:b],labels[:b]),
                               one_nn=100*np.mean(labels[indices]==truth)))
    if output:
        tmp=root/"one_nn.tmp"
        with tmp.open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(output[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(output)
        tmp.replace(root/"one_nn.csv")
    print("Verified",len(output),"1NN records",HEADS[rep],flush=True)


def collect_nearest():
    nearest={}
    for rep,head in enumerate(HEADS, start=1):
        root=STUDY/str(head)
        path=root/"one_nn.csv"
        if not path.exists():
            continue
        plan=worker.source.read(root/"plan.json")
        with path.open() as f:
            for r in csv.DictReader(f):
                c,arm,b=r["condition"],r["method"],int(r["budget"])
                key=(head,c,arm,b)
                noise=plan["noises"][c]
                if (int(r["seed"]),int(r["replicate"]),r["annotation_sha256"],r["noise_draw"])!=(head,rep,noise["observed_sha256"],str(noise["draw"] or "")):
                    raise ValueError("Independent 1NN row uses a different fold or annotation")
                if arm not in ARMS or b not in BUDGETS or key in nearest:
                    raise ValueError("Unexpected or duplicate 1NN checkpoint")
                nearest[key]=r
    if nearest:
        fields=["condition","method","budget","seed","replicate","noise_draw","annotation_sha256","membership_key","one_nn"]
        tmp=STUDY/"one_nn.tmp"
        with tmp.open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=fields,lineterminator="\n")
            writer.writeheader()
            writer.writerows(nearest[key] for key in sorted(nearest))
        tmp.replace(STUDY/"one_nn.csv")
    print(len(nearest),"merged independent 1NN checks",flush=True)
    return nearest


def collect():
    out=[]
    nearest=collect_nearest()
    for rep,c,arm in TASKS:
        root=STUDY/str(HEADS[rep])
        plan=worker.source.read(root/"plan.json")
        folder=root/"trajectories"/f"{c}_{arm}"
        files=sorted(folder.glob("budget_*/metrics.json"))
        if not files:
            continue
        eligible=np.load(root/"inputs/eligible.npy")
        noise=plan["noises"][c]
        with np.load(folder/"order.npz") as h:
            rows,labels=h["rows"],h["labels"]
        verify(rows,labels,eligible,worker.AcquiredOracle(noise["observed_path"],eligible,noise["observed_sha256"]))
        for f in files:
            r=worker.source.read(f)
            b=int(f.parent.name.split("_")[-1])
            model=worker.source.read(Path(r["classifier_result"]))
            if (r["method"],r["condition"],r["annotation_budget"],r["full_test_count"],checkpoint_seed(model))!=(arm,c,b,10000,HEADS[rep]):
                raise ValueError("Unexpected native record")
            key=worker.study.membership_key(rows[:b],labels[:b])
            if key!=r["membership_key"]:
                raise ValueError("Mismatched confirmation history")
            cpu=nearest.get((HEADS[rep],c,arm,b))
            if cpu is not None and (cpu["membership_key"]!=key or cpu["annotation_sha256"]!=noise["observed_sha256"]
                                    or abs(float(cpu["one_nn"])-r["accuracy_1nn_percent"])>.021):
                raise ValueError("Independent CPU replay differs from the fitted history")
            out.append(dict(condition=c,method=arm,budget=b,seed=HEADS[rep],replicate=rep+1,noise_draw=noise["draw"],
                            annotation_sha256=noise["observed_sha256"],membership_key=key,
                            mlp=r["classifier_accuracy_percent"],one_nn=r["accuracy_1nn_percent"]))
    if out:
        tmp=STUDY/"accuracy.tmp"
        with tmp.open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(out)
        tmp.replace(STUDY/"accuracy.csv")
    print(len(out),"confirmed scores",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["prepare","collect","collect-nearest","precompute","replay",*map(str,range(len(TASKS)))])
    p.add_argument("index",type=int,nargs="?")
    args=p.parse_args()
    action=args.action
    if action=="prepare":
        prepare()
    elif action=="replay":
        replay(args.index)
    elif action=="precompute":
        precompute_orders(args.index)
    elif action=="collect":
        with worker.lock(STUDY/"export.lock"):
            collect()
    elif action=="collect-nearest":
        with worker.lock(STUDY/"export.lock"):
            collect_nearest()
    else:
        run(int(action))
