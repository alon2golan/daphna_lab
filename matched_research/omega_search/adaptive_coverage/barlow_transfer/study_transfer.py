"""Transfer a frozen target-weight rule with its baselines to Barlow Twins."""
import argparse
import csv
import importlib.util
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.sparse import load_npz, save_npz

import native
from native import worker
from nearest import write
from selector import Continuation, prepare as sparse_cache
from snapshot_io import use_copied_inputs
from weight import radius_graph, target_weights
from weights import target_weights as bootstrap_weights


ROOT = Path(__file__).resolve().parent
BANK = Path("/cs/labs/daphna/itai.david/representations_bank/cifar-100_barlow_twins")
TRAIN_SHA = "dbd9248206dc68127ec7eb0665fc6d1c4c7e7d5fd09f93d98be62154465f3846"
TEST_SHA = "49652980b0960d5da52ff107dd58607c8735caa89c86831c12e14c23c6e7b621"
ENCODER = "Barlow Twins"
INDEPENDENT_START = ("probcover",)
BLIND = ("maxherding","uncovered_support","probcover")
CPU = [("geometry",m) for m in BLIND] + [(c,m) for c in native.CONDITIONS for m in ("bootstrap","outer_bootstrap_support")]
METHODS = (*BLIND,"bootstrap","uherding","outer_bootstrap_support")
BUDGETS = tuple(range(100,2001,100))
SCREEN = (400,800,1200,1600,2000)
digest = worker.a.manifests.file_hash


def prepare():
    original = worker.checked_plan(native.GRID)
    prov = worker.source.read(native.GRID/"inputs/provenance.json")
    manifest = yaml.safe_load(Path(prov["manifest"]).read_text())
    for split,sha in (("train",TRAIN_SHA),("test",TEST_SHA)):
        features = BANK/f"{split}.npy"
        labels = BANK/f"{split}_targets.npy"
        if digest(features)!=sha or digest(features)==prov["sha256"][split+".features"]:
            raise ValueError("Wrong independent feature bank")
        np.testing.assert_array_equal(np.load(labels),np.load(prov["files"][split+".labels"]))
        manifest[split].update(features=str(features), labels=str(labels))
    np.testing.assert_array_equal(np.load(BANK/"train_targets.npy"),np.load(native.HUMAN/"clean.npy"))
    if digest(native.HUMAN/"human.npy")!=native.HUMAN_HASH or original["noises"]["cifar100n"]["observed_sha256"]!=native.HUMAN_HASH:
        raise ValueError("Wrong official human vector")
    manifest["representation"]=dict(name=ENCODER,source=str(BANK),paper_embedding=False)
    manifest["alignment"]="The bank's own full train and test target vectors match the canonical CIFAR-100 fine labels in row order."
    worker.write(ROOT/"manifest.json",manifest)
    data,_,preflight=worker.source.preflight(str(ROOT/"manifest.json"),1,300,0)
    dest=ROOT/"inputs"
    dest.mkdir(exist_ok=True)
    names=set(original["input_sha256"]) | {"eligible.npy","provenance.json","prior_fits.json"}
    for name in names-{"provenance.json","prior_fits.json"}:
        path=dest/name
        path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            path.symlink_to((native.GRID/"inputs"/name).resolve())
    worker.write(dest/"provenance.json",data.provenance)
    worker.write(dest/"prior_fits.json",{})
    plan=dict(original,preflight=preflight,methods=list(METHODS),geometry=str(ROOT/"geometry"),
              geometry_ready=None,prior_model_candidates=0)
    plan["tasks"]=[dict(id=f"{c}_{m}",method=m,condition=c,noise_type=plan["noises"][c]["type"],
                        noise_rate=plan["noises"][c]["requested_rate"]) for c in native.CONDITIONS for m in METHODS]
    plan["input_sha256"]={name:digest(dest/name) for name in names}
    plan["requested_evaluations"]=len(plan["tasks"])*len(SCREEN)
    worker.write(ROOT/"plan.json",plan)
    if len(data.train_features)!=50000 or len(data.test_features)!=10000 or data.classes!=100:
        raise ValueError("Mismatched CIFAR-100 split")


def geometry():
    plan=worker.checked_plan(ROOT)
    arrays,eligible,_=worker.load_data(ROOT,plan)
    unit=worker.a.unit_features(arrays["train.features"][eligible])
    location=ROOT/"geometry"
    location.mkdir(exist_ok=True)
    file=location/"rbf.npy"
    if not file.exists():
        worker.geometry._save_rbf(file,unit,device="cpu")
    matrix=np.load(file,mmap_mode="r")
    first,_=worker.study.query(matrix,np.empty(0,dtype=int),np.ones(len(unit)))
    cache=location/"cache"
    sha=digest(file)
    if not (cache/"cache.json").exists():
        sparse_cache(matrix,first,cache,sha)
    np.testing.assert_array_equal(first,np.load(cache/"first.npy"))
    if worker.source.read(cache/"cache.json")["rbf_sha256"]!=sha:
        raise ValueError("Cached Gaussian distances differ")
    z=torch.from_numpy(np.ascontiguousarray(unit))
    origin=[]
    targets=[]
    for start in range(0,len(z),128):
        distance=torch.cdist(z[start:start+128],z)
        row,col=torch.where(distance<.65)
        origin.append(row.numpy()+start)
        targets.append(col.numpy())
    graph=radius_graph((np.concatenate(origin),np.concatenate(targets)),len(z))
    save_npz(location/"radius.npz",graph)
    worker.write(location/"identity.json",dict(rbf=sha,radius=digest(location/"radius.npz"),feature_sha=TRAIN_SHA,
                 test_sha=TEST_SHA,eligible_sha=digest(ROOT/"inputs/eligible.npy"),edges=graph.nnz,
                 first_sha=digest(cache/"first.npy"),radius_distance=.65))
    print(f"Verified {ENCODER} geometry and first 100",len(z),graph.nnz,flush=True)


def history_path(c,m):
    return ROOT/"orders"/("geometry" if m in BLIND else c)/(m+".npz")


def released_probcover(graph):
    filename=native.PROJECTS/"cifar100_probcover_all_20261202/run.py"
    spec=importlib.util.spec_from_file_location("plain_reference",filename)
    pc=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pc)
    release,_=pc.selectors()
    coords=graph.tocoo()
    edges=np.stack((coords.row,coords.col))
    selected=np.empty(0,dtype=int)
    for _ in BUDGETS:
        picks=pc.query(release,None,edges,selected,np.ones(graph.shape[0]))
        selected=np.r_[selected,picks]
    return selected


def select(i, margin=False):
    c,m=(native.CONDITIONS[i],"uherding") if margin else CPU[i]
    plan=worker.checked_plan(ROOT)
    arrays,eligible,cfg=worker.load_data(ROOT,plan)
    loc=ROOT/"geometry"
    proof=worker.source.read(loc/"identity.json")
    if (proof["radius"]!=digest(loc/"radius.npz") or proof["eligible_sha"]!=digest(ROOT/"inputs/eligible.npy")
            or proof["rbf"]!=worker.source.read(loc/"cache/cache.json")["rbf_sha256"]):
        raise ValueError("Changed transfer geometry")
    graph=load_npz(loc/"radius.npz")
    matrix=np.load(loc/"rbf.npy",mmap_mode="r")
    path=history_path(c,m)
    path.parent.mkdir(parents=True,exist_ok=True)
    known=np.empty(0,dtype=int)
    if m=="probcover":
        selected=released_probcover(graph)
    else:
        state=Continuation(loc/"cache")
        selected=np.load(loc/"cache/first.npy")
        if m not in BLIND:
            noise=plan["noises"][c]
            oracle=worker.AcquiredOracle(noise["observed_path"],eligible,noise["observed_sha256"])
            known=oracle.query(eligible[selected])
        if m=="uherding":
            raw=np.asarray(arrays["train.features"][eligible])
            normalized=worker.a.unit_features(raw)
        for budget in BUDGETS[1:]:
            if m=="uherding":
                omega,_=worker.evaluate.calibrated_margin(raw,normalized,selected,known,cfg,path.parent/f"cal_{len(selected):04d}")
            elif m=="maxherding":
                omega=np.ones(len(eligible))
            elif m=="uncovered_support":
                omega,_=target_weights(graph,selected,np.zeros(len(selected),dtype=int),m)
            else:
                bootstrap=bootstrap_weights(matrix,selected,known,"bootstrap")
                omega=bootstrap if m=="bootstrap" else target_weights(graph,selected,known,m,bootstrap=bootstrap)[0]
            new,gains=state.query(omega)
            if budget==200:
                exact,ref_gains=worker.study.query(matrix,selected,omega)
                np.testing.assert_array_equal(new,exact)
                np.testing.assert_allclose(gains/(len(eligible)-len(selected)),ref_gains,rtol=2e-12,atol=1e-15)
            selected=np.r_[selected,new]
            if m not in BLIND:
                known=np.r_[known,oracle.query(eligible[new])]
    if len(selected)!=2000 or len(np.unique(selected))!=2000:
        raise ValueError("Incomplete transfer history")
    worker.study.save_npz(path,rows=eligible[selected],local=selected,known=known)
    print(c,m,len(selected),"transferred purchases",flush=True)


def evaluate(i,mode):
    plan=worker.checked_plan(ROOT)
    use_copied_inputs(worker.evaluate.inputs)
    t=plan["tasks"][i]
    c,m=t["condition"],t["method"]
    arrays,eligible,cfg=worker.load_data(ROOT,plan)
    if cfg.RNG_SEED!=0 or cfg.OPTIM.MAX_EPOCH!=300:
        raise ValueError("Unmatched head protocol")
    with np.load(history_path(c,m)) as h:
        rows=h["rows"]
        saved=h["known"]
        np.testing.assert_array_equal(eligible[h["local"]],rows)
        if m not in INDEPENDENT_START:
            np.testing.assert_array_equal(h["local"][:100],np.load(ROOT/"geometry/cache/first.npy"))
    noise=plan["noises"][c]
    observed=worker.AcquiredOracle(noise["observed_path"],eligible,noise["observed_sha256"]).query(rows)
    if m not in BLIND:
        np.testing.assert_array_equal(observed,saved)
    train=worker.a.unit_features(arrays["train.features"][rows])
    test=worker.a.unit_features(arrays["test.features"])
    truth=np.load(BANK/"test_targets.npy")
    out=[]
    folder=ROOT/"trajectories"/t["id"]
    folder.mkdir(parents=True,exist_ok=True)
    for b in BUDGETS if mode in ("nn","full") else SCREEN:
        chosen,y=rows[:b],observed[:b]
        key=worker.study.membership_key(chosen,y)
        pred,_=worker.evaluate.one_nn(train[:b],y,test,device="cpu")
        nn=float(100*np.mean(pred==truth))
        row=dict(condition=c,method=m,budget=b,seed=0,membership_key=key,annotation_sha256=noise["observed_sha256"],one_nn=nn)
        if mode!="nn":
            with worker.lock(ROOT/"fit_locks"/(key+".lock")):
                score=worker.evaluate.checkpoint(ROOT,folder/f"budget_{b:04d}",plan,t,arrays,chosen,y,
                                                 eligible[~np.isin(eligible,chosen)],{})
            if (score["membership_key"]!=key or score["full_test_count"]!=10000
                    or abs(nn-score["accuracy_1nn_percent"])>.021):
                raise ValueError("Encoder-specific fit and independent reader disagree")
            row.update(mlp=score["classifier_accuracy_percent"],one_nn=score["accuracy_1nn_percent"])
        out.append(row)
        write(folder/("one_nn.csv" if mode=="nn" else "accuracy.csv"),out)


def collect():
    plan=worker.checked_plan(ROOT)
    for f in ("one_nn.csv","accuracy.csv"):
        rows=[]
        for t in plan["tasks"]:
            path=ROOT/"trajectories"/t["id"]/f
            if path.exists():
                with path.open() as stream:
                    group=list(csv.DictReader(stream))
                if any((r["method"],r["condition"],r["annotation_sha256"])!=(t["method"],t["condition"],
                        plan["noises"][t["condition"]]["observed_sha256"]) for r in group):
                    raise ValueError("Mismatched export")
                rows.extend(group)
        if rows:
            write(ROOT/f,rows)
        print(f,len(rows),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("prepare","geometry","select","margin","nn","screen","full","collect"))
    cli.add_argument("index",nargs="?",type=int)
    a=cli.parse_args()
    if a.action=="prepare":
        prepare()
    elif a.action=="geometry":
        geometry()
    elif a.action in ("select","margin"):
        select(a.index,a.action=="margin")
    elif a.action=="collect":
        collect()
    else:
        evaluate(a.index,a.action)
