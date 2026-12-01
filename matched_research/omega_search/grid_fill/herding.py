"""Complete missing seed-zero acquisition and classifier cells using the archive workers."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np

from deep_al.vast_noisy.herding20261119 import worker
from deep_al.vast_noisy.noise import generate_noise

PROJECTS = Path("/cs/labs/daphna/tomn/projects")
ROOT = PROJECTS / "cifar100_grid_fill_20261201"
STOCK = PROJECTS / "cifar100_herding_20261119/study"
HUMAN = PROJECTS / "cifar100n_expansion_20261129/inputs"
FOLLOW = PROJECTS / "cifar100_js_followup_20261120/source/deep_al/vast_noisy"
METHODS = ("maxherding","uherding","js","broadcast_js","split_js","bootstrap","risk_only")
EXISTING = ("clean","sym20","asym20","asym30","asym50")
TASKS = [(c,"split_js") for c in EXISTING] + [(c,m) for c in ("sym40","asym40") for m in METHODS]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    plan = worker.checked_plan(STOCK)
    provenance = worker.source.read(STOCK / "inputs/provenance.json")
    source = Path(provenance["files"]["train.labels"])
    if digest(source) != provenance["sha256"]["train.labels"]:
        raise ValueError("Original label bank checksum changed")
    clean = np.load(source)
    np.testing.assert_array_equal(clean, np.load(HUMAN / "clean.npy"))
    if digest(HUMAN / "human.npy") != "fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319":
        raise ValueError("Fixed human labels changed")
    human_root = HUMAN.parent / "herding/reference"
    np.testing.assert_array_equal(np.load(STOCK/"inputs/eligible.npy"),np.load(human_root/"inputs/eligible.npy"))
    plan["noises"]["cifar100n"] = worker.source.read(human_root/"plan.json")["noises"]["cifar100n"]
    dataset = SimpleNamespace(train_labels=clean, classes=100, dataset="cifar100")
    groups = PROJECTS / "cifar100_published_controls_45k_20261129/inputs/superclasses.json"
    for kind in ("sym","asym"):
        for percent in (30,50,40):
            answers, transition, info, _ = generate_noise(dataset,kind,percent/100,0,str(groups))
            if percent != 40:
                np.testing.assert_array_equal(answers,np.load(plan["noises"][f"{kind}{percent}"]["observed_path"]))
                continue
            path = ROOT/f"{kind}40_observed.npy"
            if path.exists():
                np.testing.assert_array_equal(np.load(path),answers)
            else:
                np.save(path,answers)
            info.update(dataset="cifar100",input_sha256=plan["noises"][f"{kind}30"]["input_sha256"])
            bundle = ROOT/f"{kind}40.npz"
            if bundle.exists():
                with np.load(bundle) as archive:
                    np.testing.assert_array_equal(archive["observed"],answers)
                    np.testing.assert_array_equal(archive["transition"],transition)
            else:
                np.savez(bundle,observed=answers,transition=transition,metadata=json.dumps(info,sort_keys=True))
            plan["noises"][f"{kind}40"] = dict(info,path=str(bundle),sha256=digest(bundle),
                                              observed_path=str(path),observed_sha256=digest(path))
            print(path,digest(path),info["realized_rate"],flush=True)
    stock_tasks = plan["tasks"]
    tasks = []
    for condition,method in TASKS:
        source_condition = condition.replace("40","30")
        ref = next(t for t in stock_tasks if t["condition"] == source_condition and t["method"]=="maxherding")
        tasks.append(dict(ref,id=f"{condition}_{method}",condition=condition,method=method,
                          noise_rate=plan["noises"][condition]["requested_rate"]))
    plan.update(tasks=tasks,methods=list(METHODS),requested_evaluations=len(tasks)*len(plan["budgets"]))
    if not (ROOT/"inputs").exists():
        (ROOT/"inputs").symlink_to(STOCK/"inputs",target_is_directory=True)
    (ROOT/"uniform").mkdir(exist_ok=True)
    for f in (STOCK/"uniform").glob("after_*.npz"):
        if not (ROOT/"uniform"/f.name).exists():
            shutil.copy2(f,ROOT/"uniform"/f.name)
    worker.write(ROOT/"plan.json",plan)


def run(index):
    from snapshot_io import use_copied_inputs
    use_copied_inputs(worker.evaluate.inputs)
    plan = worker.checked_plan(ROOT)
    task = plan["tasks"][index]
    condition,method = TASKS[index]
    if task["id"] != f"{condition}_{method}":
        raise ValueError("Changed array task ordering")
    if condition in EXISTING:
        import replay_native
        replay_native.verify_split_reference(condition,plan)
        replay_native.run(task["id"],ROOT)
        return
    if method in ("maxherding","uherding","js"):
        worker.run(ROOT,plan,task)
        return
    from weights import target_weights
    import deep_al.vast_noisy as noisy
    noisy.__path__.append(str(FOLLOW))
    from deep_al.vast_noisy.herding_js_followup20261120 import core
    from committee import split_views
    graph = worker.geometry.load(plan["geometry"],"teacher") if method in ("split_js","broadcast_js") else None
    matrix = worker.similarity(plan)
    original = worker.study.acquisition_weights

    def scores(unused_graph, labeled, observed, classes):
        if method == "broadcast_js":
            w,_ = core.acquisition_weights(graph,labeled,observed,classes,
                                          dict(weight="broadcast_js",broadcast="both",rounds=3))
        elif method == "split_js":
            p,q,_,_ = split_views(core,graph,labeled,observed,classes)
            w = 1 + core.pairwise_js(p,q) / np.log(2)
        else:
            w = target_weights(matrix,labeled,observed,"bootstrap")
            if method == "risk_only":
                w = w - 1
                if not np.any(w>0):
                    w = np.ones(len(w))
        return w, {}

    worker.js_replay = scores
    worker.study.acquisition_weights = lambda name,size,labeled,js=None,margin=None: original("js",size,labeled,js=js)
    worker.run(ROOT,plan,task)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index",nargs="?",type=int,choices=range(len(TASKS)))
    args=parser.parse_args()
    if args.index is None:
        prepare()
    else:
        run(args.index)
