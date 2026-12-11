"""Independent 40k SimCLR confirmation of the radius-center bootstrap curves."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import sparse
import study_transfer as native
from deep_al.vast_noisy.noise import generate_noise
from uncertainty_curve import acquire_curve

P=native.native.PROJECTS
ROOT=P/"cifar100_simclr_curvature_confirmation_20261211"
STOCK=P/"cifar100_covsplit_20261208/simclr"
POOL=P/"cifar100_broadcast_margin_20261129/sparse/replication_40000/20261207/eligible_training_rows.npy"
POOL_SHA="fab44e31b717ad6a822f5de727df8d7e79a71d0c7be50ceef7a4a7467d4169e6"
CASES=("sym20","sym30","sym40","sym50","clean","cifar100n")
REFS=("maxherding","uherding","probcover","pc_calibrated")
LINEAR="radius_outer_bootstrap"
CURVES=(LINEAR, LINEAR+"_exp", LINEAR+"_log")
TASKS=[(c,m) for c in CASES for m in REFS+CURVES]
PILOT=(100,400,800,1400)


def read(path):
    return json.loads(path.read_text())


def prepare():
    old=native.worker.checked_plan(STOCK)
    assert (old["eligible_count"],old["seed"],old["epochs"],old["test_count"])==(45000,0,300,10000)
    prov=read(STOCK/"inputs/provenance.json")
    assert all(native.digest(Path(prov["files"][k]))==sha for k,sha in prov["sha256"].items())
    clean=np.load(prov["files"]["train.labels"])
    np.testing.assert_array_equal(clean,np.load(native.native.HUMAN/"clean.npy"))
    assert native.digest(Path(old["noises"]["cifar100n"]["observed_path"]))==native.native.HUMAN_HASH
    assert native.digest(POOL)==POOL_SHA
    pool=np.load(POOL)
    original=np.load(STOCK/"inputs/eligible.npy")
    val=np.load(STOCK/"inputs/partitions/validation_indices.npy")
    assert len(pool)==len(np.unique(pool))==40000 and np.isin(pool,original).all() and len(original)==45000
    assert len(val)==5000 and not np.intersect1d(val,pool).size
    dest=ROOT/"inputs"
    dest.mkdir(exist_ok=True)
    for f in (STOCK/"inputs").iterdir():
        src=POOL if f.name=="eligible.npy" else f
        target=dest/f.name
        if not target.exists(): target.symlink_to(src.resolve())
        assert target.resolve()==src.resolve()
    data=SimpleNamespace(train_labels=clean,classes=100,dataset="cifar100")
    noises={c:old["noises"][c] for c in CASES[4:]}
    for c in CASES[:4]:
        n=old["noises"][c]
        rate=n["requested_rate"]
        labels0,t0,_,_=generate_noise(data,"sym",rate,0)
        np.testing.assert_array_equal(labels0,np.load(n["observed_path"]))
        labels,t,info,_=generate_noise(data,"sym",rate,3)
        np.testing.assert_array_equal(t,t0)
        assert np.count_nonzero(labels!=clean)==info["noisy_count"]==round(rate*len(clean))
        path=ROOT/(c+"_observed.npy")
        if path.exists():
            np.testing.assert_array_equal(labels,np.load(path))
        else:
            np.save(path,labels)
        digest=native.digest(path)
        assert digest!=n["observed_sha256"]
        noises[c]=dict(info,observed_path=str(path),observed_sha256=digest)
    tasks=[dict(id=f"{c}_{m}",condition=c,method=m,noise_type=noises[c]["type"],noise_rate=noises[c]["requested_rate"]) for c,m in TASKS]
    plan=dict(old,eligible_count=len(pool),pool_seed=20261207,annotation_draw=3,methods=list(REFS+CURVES),noises=noises,tasks=tasks,
              input_sha256=dict(old["input_sha256"],**{"eligible.npy":POOL_SHA}),geometry=str(ROOT/"geometry"),
              budgets=list(PILOT),requested_evaluations=len(TASKS)*len(PILOT))
    native.worker.write(ROOT/"plan.json",plan)
    native.worker.checked_plan(ROOT)
    # RBF entries and strict-radius edges depend only on the two sample embeddings.
    source=STOCK/"geometry"
    identity=read(source/"identity.json")
    assert native.digest(source/"rbf.npy")==identity["rbf"] and native.digest(source/"radius.npz")==identity["radius"]
    index=np.full(len(clean),-1,int)
    index[original]=np.arange(len(original))
    local=index[pool]
    matrix=np.load(source/"rbf.npy",mmap_mode="r")
    geom=ROOT/"geometry"
    geom.mkdir(exist_ok=True)
    out=geom/"rbf.npy"
    if not out.exists():
        tmp=out.with_suffix(".pending")
        new=np.lib.format.open_memmap(tmp,mode="w+",dtype=matrix.dtype,shape=(len(pool),len(pool)))
        for start in range(0,len(pool),64):
            sl=slice(start,start+64)
            new[sl]=matrix[local[sl]][:,local]
        del new
        tmp.replace(out)
    new=np.load(out,mmap_mode="r")
    check=np.arange(0,len(pool),127)
    np.testing.assert_array_equal(new[check][:,check],matrix[local[check]][:,local[check]])
    graph=sparse.load_npz(source/"radius.npz").tocsr()[local][:,local].tocsr()
    graph.sort_indices()
    sparse.save_npz(geom/"radius.npz",graph)
    first,_=native.worker.study.query(new,np.empty(0,int),np.ones(len(pool)))
    sha=native.digest(out)
    if not (geom/"cache/cache.json").exists():
        native.sparse_cache(new,first,geom/"cache",sha)
    np.testing.assert_array_equal(first,np.load(geom/"cache/first.npy"))
    assert read(geom/"cache/cache.json")["rbf_sha256"]==sha
    native.worker.write(geom/"identity.json",dict(rbf=sha,radius=native.digest(geom/"radius.npz"),eligible_sha=POOL_SHA,
                        edges=graph.nnz,feature_sha=prov["sha256"]["train.features"],test_sha=prov["sha256"]["test.features"],radius_distance=.65))
    print("Verified separate 40k pool, four fresh annotations, geometry and seed-zero native head", flush=True)


def calibrate():
    # Reuse the exact existing label-free calibration, changing only its input pool.
    filename=P/"covherding_balanced_coverage_20261211/geometry.py"
    spec=importlib.util.spec_from_file_location("pilot_calibration",filename)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    parent_source=module.source
    def inputs(_):
        features,sha,_,_,_,k=parent_source("simclr")
        graph=ROOT/"geometry/radius.npz"
        return features,sha,POOL,graph,sparse.load_npz(graph).astype(bool),k
    module.source=inputs
    module.CAMP=ROOT/"calibration"
    module.run("simclr","cpu")
    folder=module.CAMP/"simclr"
    meta=read(folder/"geometry.json")
    graph=sparse.load_npz(folder/"graph.npz")
    native.BUDGETS=tuple(range(100,1401,100))
    chosen=native.released_probcover(graph)
    if meta["delta"]==.65:
        with np.load(native.history_path("geometry","probcover")) as fixed:
            np.testing.assert_array_equal(chosen,fixed["local"][:len(chosen)])
    save("geometry","pc_calibrated",chosen,np.empty(0,int))


def save(c,m,indices,known):
    indices=np.asarray(indices)
    eligible=np.load(POOL)
    assert indices.dtype.kind in "iu" and len(indices)==len(np.unique(indices)) and indices.min()>=0 and indices.max()<len(eligible)
    path=native.history_path(c,m)
    path.parent.mkdir(exist_ok=True,parents=True)
    native.worker.study.save_npz(path,local=indices,rows=eligible[indices],known=known)


def setup_orders():
    for m in ("maxherding","probcover"):
        native.CPU=[("geometry",m)]
        native.select(0)
    # Replay the original implementation on this new pool and compare its
    # first nontrivial batch to the prospective linear hook. Complete clean
    # reference history is kept for use at all pilot budgets.
    from split_rules import acquire
    matrix=np.load(ROOT/"geometry/rbf.npy",mmap_mode="r")
    graph=sparse.load_npz(ROOT/"geometry/radius.npz")
    with np.load(native.history_path("geometry","probcover")) as h:
        first=h["local"][:100]
    old,observed=acquire(matrix,graph,ROOT/"geometry/cache",LINEAR,first,oracle("clean"))
    new,labels=acquire_curve(matrix,graph,ROOT/"geometry/cache","linear",first,oracle("clean"),max_budget=200)
    np.testing.assert_array_equal(new,old[:200])
    np.testing.assert_array_equal(labels,observed[:200])
    save("clean",LINEAR,old[:1400],observed[:1400])
    print("Original linear 200-label order and observations reproduced exactly",flush=True)


def oracle(c):
    eligible=np.load(POOL)
    n=native.worker.checked_plan(ROOT)["noises"][c]
    gate=native.worker.AcquiredOracle(n["observed_path"],eligible,n["observed_sha256"])
    return lambda i:gate.query(eligible[i])


def select(index):
    c,m=TASKS[index]
    if m=="uherding":
        native.select(native.native.CONDITIONS.index(c),margin=True)
        return
    assert m in CURVES
    if c=="clean" and m==LINEAR:
        assert native.history_path(c,m).exists()
        return
    with np.load(native.history_path("geometry","probcover")) as h:
        first=h["local"][:100]
    matrix=np.load(ROOT/"geometry/rbf.npy",mmap_mode="r")
    graph=sparse.load_npz(ROOT/"geometry/radius.npz")
    shape="linear" if m==LINEAR else m.rsplit("_",1)[1]
    order,labels=acquire_curve(matrix,graph,ROOT/"geometry/cache",shape,first,oracle(c),max_budget=1400)
    np.testing.assert_array_equal(labels,oracle(c)(order))
    save(c,m,order,labels)


def fit(index):
    # The native evaluator holds fit_locks/<membership>.lock around each call.
    # Supply its supported prior-result cache only for the same ordered IDs and
    # observed labels within this one frozen feature bank, split, and seed.
    original=native.worker.evaluate.checkpoint
    records=ROOT/"paired_fit_sources"
    records.mkdir(exist_ok=True)
    def checkpoint(root,folder,plan,task,arrays,chosen,labels,remaining,prior):
        key=native.worker.study.membership_key(chosen,labels)
        record=records/(key+".json")
        if record.exists():
            prior={key:read(record)["result"]}
        score=original(root,folder,plan,task,arrays,chosen,labels,remaining,prior)
        assert score["membership_key"]==key
        if not record.exists():
            path=Path(folder)/"classifier/result.json"
            assert path.is_file()
            native.worker.write(record,dict(result=str(path)))
        return score
    native.worker.evaluate.checkpoint=checkpoint
    native.SCREEN=PILOT
    native.evaluate(index,"screen")


def collect():
    plan=native.worker.checked_plan(ROOT)
    rows=[]
    for c,m in TASKS:
        with (ROOT/"trajectories"/f"{c}_{m}"/"accuracy.csv").open() as f:
            series=list(csv.DictReader(f))
        assert [int(r["budget"]) for r in series]==list(PILOT)
        with np.load(native.history_path(c,m)) as h:
            idx,ids=h["local"],h["rows"]
        np.testing.assert_array_equal(np.load(POOL)[idx],ids)
        labels=oracle(c)(idx)
        for r in series:
            b=int(r["budget"])
            assert (r["condition"],r["method"],r["seed"],r["annotation_sha256"])==(c,m,"0",plan["noises"][c]["observed_sha256"])
            assert r["membership_key"]==native.worker.study.membership_key(ids[:b],labels[:b])
            rows.append(dict(r,annotation_draw=3 if c.startswith("sym") else "fixed",pool_seed=20261207))
    native.write(ROOT/"accuracy.csv",rows)
    scores={(r["condition"],r["method"],int(r["budget"])):r for r in rows}
    pairs=[]
    for c in CASES:
        for candidate in (*CURVES,"both"):
            for b in PILOT:
                members=CURVES[1:] if candidate=="both" else (candidate,)
                pair=dict(condition=c,candidate=candidate,budget=b)
                for metric in ("mlp","one_nn"):
                    val=min(float(scores[c,m,b][metric]) for m in members)
                    pair[metric+"_best_reference_gain"]=round(val-max(float(scores[c,m,b][metric]) for m in REFS),6)
                    for m in (*REFS,LINEAR):
                        pair[metric+"_minus_"+m]=round(val-float(scores[c,m,b][metric]),6)
                pairs.append(pair)
    native.write(ROOT/"paired.csv",pairs)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=("prepare","setup","calibrate","select","fit","collect"))
    cli.add_argument("index",nargs="?",type=int)
    args=cli.parse_args()
    native.ROOT=ROOT
    native.BANK=Path(read(STOCK/"inputs/provenance.json")["files"]["test.labels"]).parent
    native.BLIND=("maxherding","probcover","pc_calibrated")
    native.INDEPENDENT_START=("probcover","pc_calibrated",*CURVES)
    if args.action=="fit": fit(args.index)
    elif args.action=="setup": setup_orders()
    elif args.action=="select": select(args.index)
    else: globals()[args.action]()
