"""Netta NPC, Weighted NPC and authors' ProbCover on the exact herding candidate split."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import run_official as npc

BASE = Path("/cs/labs/daphna/tomn/projects")
OFFICIAL = BASE / "cifar_matched_npc_20261127"
STOCK = BASE / "cifar100_herding_20261119/study"
HUMAN = BASE / "cifar100n_expansion_20261129/inputs"
WORK = BASE / "cifar100_published_controls_45k_20261129"
CONDITIONS = ("cifar100n","sym50","clean","asym50","sym30","asym30","sym20","asym20")
ARMS = ("npc","weighted_npc","probcover")
TASKS = [(c,a) for c in CONDITIONS for a in ARMS]
WRAPPER_SHA = "d5db57a7116111953ffdaa046b9f6369b6f6682f0fd02cbc04511330631db6b4"
ELIGIBLE_SHA = "95fc64b216a9ab2c3794df0022ce7784ad1cf69022437b0a703b1aac72a7961c"
PC_COMMIT = "4097a71c348f60492ab22be0c4c9da224e637af6"
PC_SHA = "7be124e6335b3a3be5ac59a5fe5086c32f9a5437cf2f1772815439f29ceb6e92"
PC_DATA = "4f39a05b230490f0d1720c39ac55bd5793461dd039d4e52cf0b521955a69ac79"
HUMAN_SHA = "fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319"


def read(path):
    return json.loads(path.read_text())


def verify(path, sha):
    if npc.file_sha256(path) != sha:
        raise ValueError(f"Changed immutable data or source: {path}")


def prepare():
    original = OFFICIAL / "inputs"
    meta, _ = npc.read_inputs(original)
    stock = read(STOCK / "plan.json")
    bank = read(STOCK / "inputs/provenance.json")
    for k in ("train","test"):
        for source, alias in (("features","features"),("labels","targets")):
            if bank["sha256"][f"{k}.{source}"] != meta["bank_sha256"][f"{k}_{alias}"]:
                raise ValueError("The official and herding banks differ")
    clean = np.load(original/"train_targets.npy")
    np.testing.assert_array_equal(np.load(HUMAN/"clean.npy"), clean)
    verify(HUMAN/"human.npy", HUMAN_SHA)
    verify(STOCK/"inputs/eligible.npy", ELIGIBLE_SHA)
    ids = np.load(STOCK/"inputs/eligible.npy")
    if len(set(ids)) != 45000 or ids.shape != (45000,) or ids.min()<0 or ids.max()>=50000:
        raise ValueError("Unexpected eligible subset")
    inputs = WORK/"inputs"
    if inputs.exists():
        check_inputs()
        return
    staging = WORK / "preparing_inputs"
    staging.mkdir()
    np.save(staging/"global_rows.npy", ids)
    for name in ("train_features","train_targets"):
        np.save(staging / (name+".npy"), np.load(original / (name+".npy"),mmap_mode="r")[ids])
    for name in ("test_features.npy","test_targets.npy","superclasses.json"):
        (staging / name).symlink_to(original/name)
    annotations = {}
    for cond in CONDITIONS:
        if cond == "cifar100n":
            path, sha = HUMAN/"human.npy", HUMAN_SHA
        else:
            noise = stock["noises"][cond]
            path, sha = Path(noise["observed_path"]), noise["observed_sha256"]
        verify(path,sha)
        vec = np.load(path)
        if vec.shape != clean.shape or not np.logical_and(vec>=0,vec<100).all():
            raise ValueError("Bad full noise vector")
        np.save(staging/f"{cond}.npy", vec[ids])
        annotations[cond] = dict(full=str(path), full_sha256=sha,
                                   subset_sha256=npc.file_sha256(staging/f"{cond}.npy"))
    hashes = {name:npc.file_sha256(staging/(name+".npy")) for name in npc.BANK_HASHES}
    npc.write_json(staging/"inputs.json",dict(meta, bank_sha256=hashes, original_sha256=meta["bank_sha256"],
                    eligible_file=str(STOCK/"inputs/eligible.npy"),eligible_sha256=ELIGIBLE_SHA,annotations=annotations))
    staging.rename(inputs)
    check_inputs()


def check_inputs():
    inputs = WORK/"inputs"
    meta = read(inputs/"inputs.json")
    if meta["original_sha256"] != npc.BANK_HASHES or meta["eligible_sha256"]!=ELIGIBLE_SHA:
        raise ValueError("Unexpected original bank")
    verify(inputs/"global_rows.npy",ELIGIBLE_SHA)
    for name,sha in meta["bank_sha256"].items():
        verify(inputs/(name+".npy"),sha)
    return meta


def load_module(file, name, sha):
    verify(file,sha)
    spec = importlib.util.spec_from_file_location(name,file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def use_authors_probcover(inputs):
    # Only the feature file path and invocation signature are adapted.
    source=WORK/"sources"
    alg=load_module(source/"prob_cover.py","authors_probcover",PC_SHA)
    loader=load_module(source/"features.py","authors_features",PC_DATA)
    loader.DATASET_FEATURES_DICT["train"]["CIFAR100"]=str(inputs/"train_features.npy")
    alg.ds_utils=loader
    from pycls.al import prob_cover
    def factory(cfg, lSet, uSet, budgetSize, delta_scheduler):
        if delta_scheduler.current_delta != 0.65 or not cfg.ACTIVE_LEARNING.PROJECT_FEATURES_TO_UNIT_SPHERE:
            raise ValueError("Changed radius or normalization")
        return alg.ProbCover(cfg,lSet,uSet,budgetSize,float(delta_scheduler.current_delta))
    prob_cover.ProbCover=factory


def run(index):
    cond,arm=TASKS[index]
    meta=check_inputs()
    inputs=WORK/"inputs"
    y_path=inputs/f"{cond}.npy"
    verify(y_path,meta["annotations"][cond]["subset_sha256"])
    observed=np.load(y_path)
    ids=np.load(inputs/"global_rows.npy")
    full_y=np.load(meta["annotations"][cond]["full"],mmap_mode="r")
    np.testing.assert_array_equal(observed,full_y[ids])
    npc.BANK_HASHES=meta["bank_sha256"]  # The original bank and immutable row mapping are verified above.
    npc.BUDGETS=tuple(range(100,2001,100))
    spec=npc.noise_spec
    npc.noise_spec=lambda condition: ("sym",.402) if condition=="cifar100n" else spec(condition)

    class FixedPoolDataset(npc.FeatureDataset):
        def __init__(self, inputs, successor, condition, seed, is_train):
            self.train=is_train
            split="train" if is_train else "test"
            self.features=np.load(inputs/f"{split}_features.npy")
            self.targets=np.load(inputs/f"{split}_targets.npy")
            self.classes=list(range(100))
            self.only_features=True
            if is_train:
                self.noisy_labels=observed
                self.is_noisy=observed!=self.targets
                self.noise_rate=npc.noise_spec(condition)[1]

    npc.FeatureDataset=FixedPoolDataset
    out=WORK/"runs"/cond/arm
    if (out/"summary.json").is_file():
        return
    original_cli=npc.official_cli
    def cli(official,argv):
        args=list(argv)
        args[args.index("--al")+1]=arm
        if arm=="probcover":
            use_authors_probcover(inputs)
        npc.write_json(out/"actual_cli.json",args)
        return original_cli(official,args)
    npc.official_cli=cli
    # Keep release dependencies isolated from the herding training package.
    # Load only the exact two pure evaluation functions from pinned source.
    import ast
    import torch
    ns=dict(np=np,torch=torch)
    originals=BASE/"cifar100_herding_20261119/source/deep_al/vast_noisy"
    native_eval=originals/"herding20261119/evaluate.py"
    native_adapter=originals/"submission20261019/adapters.py"
    ref_code=read(STOCK/"plan.json")["preflight"]["code"]["code_sha256"]
    for path,name,sha in ((native_eval,"one_nn","048aa776af50a9a8f2e04401d401ca22f341ef2a0b238cdb0570f188b75b90dc"),
                          (native_adapter,"unit_features",ref_code[str(native_adapter)])):
        verify(path,sha)
        body=[n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name==name]
        if len(body)!=1:
            raise ValueError("Missing native 1NN scoring source")
        exec(compile(ast.Module(body=body,type_ignores=[]),str(path),"exec"),ns)
    z=ns["unit_features"](np.load(inputs/"train_features.npy"))
    test=ns["unit_features"](np.load(inputs/"test_features.npy"))
    truth=np.load(inputs/"test_targets.npy")
    previous=np.empty(0,dtype=int)
    write=npc.write_json
    def record(path, value):
        nonlocal previous
        write(path,value)
        if path.name!="baseline_result.json":
            return
        with np.load(path.parent/"fit_inputs.npz") as f:
            local=f["acquired_indices"]
            answers=f["observed_labels"]
            keep=f["base_keep"]
        np.testing.assert_array_equal(local[:len(previous)],previous)
        np.testing.assert_array_equal(answers,full_y[ids[local]])
        if (keep.dtype!=np.bool_ or local.shape!=(len(previous)+100,) or
                np.unique(local).size!=len(local) or local.min()<0 or local.max()>=45000):
            raise ValueError("Unexpected acquisition or keep mask")
        previous=local.copy()
        def one(mask):
            prediction,_=ns["one_nn"](z[local[mask]],answers[mask],test,device="cuda")
            return 100*np.mean(prediction==truth)
        np.savez(path.parent/"global_history.npz",global_rows=ids[local],observed_labels=answers,kept=keep)
        readout_protocol="AUM-filtered auxiliary evaluation of original ProbCover acquisitions" if arm=="probcover" else "released NPC AUM filter and Framework 2 linear classifier"
        write(path.parent/"paired_metrics.json",dict(condition=cond,method=arm,seed=0,budget=len(local),
              one_nn_all=one(np.ones(len(local),dtype=bool)),one_nn_kept=one(keep),released_linear=value["accuracy"],
              matched_readout="Cosine 1NN on all acquired observations",filtered_readout_protocol=readout_protocol,
              kept=int(keep.sum()),global_history=str(path.parent/"global_history.npz"),test_count=len(truth),
              eligible_sha256=ELIGIBLE_SHA,annotation_sha256=meta["annotations"][cond]["full_sha256"]))
    npc.write_json=record
    npc.run(argparse.Namespace(inputs=inputs,output=out,seed=0,condition=cond,smoke=False,
                              upstream=OFFICIAL/f"active_learning_with_label_noise-{npc.UPSTREAM_COMMIT}"))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","run"))
    parser.add_argument("index",type=int,nargs="?")
    args=parser.parse_args()
    verify(Path(npc.__file__),WRAPPER_SHA)
    if args.action=="prepare":
        prepare()
    else:
        run(args.index)
