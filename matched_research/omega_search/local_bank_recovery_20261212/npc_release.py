"""Run pinned NPC/Weighted NPC and their own 500-epoch filtered classifier on this bank."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
TMP = Path("/private/tmp/local-bank-recovery-20261212")
CASES = ("clean","sym20","sym30","sym40","sym50","asym20","asym30","asym40","asym50","cifar100n")


def load_local():
    file = ROOT.parents[1] / "netta/run_official.py"
    spec = importlib.util.spec_from_file_location("native_npc_adapter",file)
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    return adapter


def verified_source(adapter, source):
    deep = source / "deep-al"
    h = hashlib.sha256()
    for path in sorted([*deep.glob("pycls/**/*.py"), *deep.glob("tools/*.py"), deep/adapter.CONFIG]):
        h.update(str(path.relative_to(deep)).encode()+b"\0"+bytes.fromhex(adapter.file_sha256(path)))
    assert h.hexdigest() == adapter.UPSTREAM_SOURCE_SHA256
    return deep


def cpu_engine(adapter, source):
    """Isolated CPU device binding. The exact upstream selector, AUM and classifier execute."""
    import torch
    import yaml
    import inspect
    deep = verified_source(adapter,source)
    os.chdir(deep/"tools")
    sys.path.insert(0,str(deep))
    sys.path.insert(0,str(deep/"tools"))
    import train_al
    from pycls.datasets.utils.features import DATASET_FEATURES_DICT
    torch.set_num_threads(1)
    torch.Tensor.cuda = lambda self, *args, **kwargs: self.cpu()
    torch.nn.Module.cuda = lambda self, *args, **kwargs: self.cpu()
    torch.cuda.FloatTensor = torch.FloatTensor
    torch.cuda.current_device = lambda: torch.device("cpu")
    # The original data-loader iteration and sampler stay intact. The feature-only
    # data are in memory; the portable process uses the single-worker implementation.
    original = torch.utils.data.DataLoader.__init__
    signature = inspect.signature(original)
    def one_worker(self, *args, **kwargs):
        values = signature.bind(self,*args,**kwargs)
        values.arguments["num_workers"] = 0
        values.arguments["pin_memory"] = False
        if values.arguments.get("persistent_workers"):
            values.arguments["persistent_workers"] = False
        original(*values.args,**values.kwargs)
    torch.utils.data.DataLoader.__init__ = one_worker
    return train_al, DATASET_FEATURES_DICT, deep/adapter.CONFIG, yaml


def mains(args):
    adapter = load_local()
    bank = args.bank_dir.resolve()
    source = args.source.resolve()
    destination = args.output.resolve()/args.device/args.condition/args.arm
    destination.mkdir(exist_ok=True,parents=True)
    manifest = json.loads((bank/"manifest.json").read_text())
    def verify(name, digest):
        path = bank/(name+".npy")
        assert adapter.file_sha256(path)==digest
        return path
    raw = verify("eligible",manifest["splits"]["eligible"]["sha256"])
    test = verify("test",manifest["splits"]["test"]["sha256"])
    rows = np.load(verify("eligible_rows",manifest["eligible_rows_sha256"]))
    ytrain = np.load(verify("train_targets",manifest["full_train_fine_sha256"]))
    ytest = np.load(verify("test_targets",manifest["full_test_fine_sha256"]))
    human_clean = np.load(args.human_clean)
    np.testing.assert_array_equal(ytrain,human_clean)
    draw = 0 if args.condition in ("cifar100n","clean") else 2026121203
    ann = manifest["annotations"][f"{args.condition}_{draw}"]
    obs = np.load(verify(f"observed_{args.condition}_{draw}",ann))[rows]
    train_targets = ytrain[rows]
    inputs = destination/"data"
    inputs.mkdir(exist_ok=True)
    for split,p in (("train",raw),("test",test)):
        dest = inputs/(split+"_features.npy")
        if not dest.exists():dest.symlink_to(p)
        assert dest.resolve()==p
    # Only fixed-feature I/O changes. The original CLI supplies every selector,
    # AUM detection, and Framework 2 fit step once for the chosen arm.
    if args.device=="cuda":
        sys.path.insert(0,str(source/"deep-al"))
        engine,paths,cfg_file,yaml=adapter.load_upstream(source)
    else:
        engine,paths,cfg_file,yaml=cpu_engine(adapter,source)
    kind = "asym" if args.condition.startswith("asym") else "sym"
    rate = .402 if args.condition=="cifar100n" else (0 if args.condition=="clean" else int(args.condition[-2:])/100)
    class Dataset(adapter.FeatureDataset):
        def __init__(self, inputs, successor, condition, seed, is_train):
            self.train=is_train
            self.features=np.load(raw if is_train else test)
            self.targets=train_targets if is_train else ytest
            self.only_features=True
            self.classes=list(range(100))
            if is_train:
                self.noisy_labels=obs
                self.is_noisy=obs!=self.targets
                self.noise_rate=rate
    adapter.FeatureDataset=Dataset
    adapter.configure_data(engine,paths,inputs,{},args.condition,0)
    cfg=yaml.safe_load(cfg_file.read_text())
    cfg["DATASET"]["REPRESENTATION_MODEL"]="byol"
    cfg["DATASET"]["ROOT_DIR"]=str(inputs)
    cfg["NOISE"]["NOISE_TYPE"]=kind
    cfg["OUT_DIR"]=str(destination)
    cfg_file=destination/"byol.yaml"
    cfg_file.write_text(yaml.safe_dump(cfg))
    cli=["--cfg",str(cfg_file),"--exp-name","published","--seed","0","--al",args.arm,
        "--initial_budget_size","0","--budget","100","--num_episodes",str(args.episodes),
        "--distance_metric","l2","--features_normalization","unit_norm","--initial_delta","0.65",
        "--delta_policy","constant","--lnl","aum","--noise_type",kind,"--noise_rate",str(rate),
        "--noise_mom_coeff","0","--use_linear_model","--max_epoch","500"]
    budgets=tuple(range(100,100*args.episodes+1,100))
    provenance=dict(device=args.device,upstream=adapter.UPSTREAM_COMMIT,source_sha256=adapter.UPSTREAM_SOURCE_SHA256,
        wrapper_sha256=adapter.file_sha256(Path(__file__).resolve()),annotation_sha256=ann,eligible_file_sha256=manifest["splits"]["eligible"]["sha256"],
        eligible_rows_sha256=manifest["eligible_rows_sha256"],cli=cli,framework=2,epochs=500,
        worker_binding="in-memory CPU single worker" if args.device=="cpu" else "stock",
        official_classifier=True,synthetic_draw=draw,bank=manifest["bank"])
    adapter.write_json(destination/"provenance.json",provenance)
    results=adapter.install_snapshot_hooks(engine,destination,budgets)
    adapter.official_cli(engine,cli)
    assert [r["budget"] for r in results]==list(budgets)
    previous=np.empty(0,dtype=int)
    for item in results:
        directory=destination/"fits"/f"{item['budget']:05d}"
        f=np.load(directory/"fit_inputs.npz")
        history=f["acquired_indices"]; known=f["observed_labels"]; keep=f["base_keep"]
        assert len(history)==len(np.unique(history))==item["budget"] and keep.sum()==item["kept"]
        np.testing.assert_array_equal(previous,history[:-100]); previous=history.copy()
        np.testing.assert_array_equal(known,obs[history])
        np.savez(directory/"global_history.npz",local=history,rows=rows[history],known=known,keep=keep)
    adapter.write_json(destination/"scores.json",results)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arm",choices=("npc","weighted_npc"))
    p.add_argument("condition",choices=CASES)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--episodes",type=int,default=14)
    p.add_argument("--bank-dir",type=Path,default=TMP/"byol")
    p.add_argument("--source",type=Path,default=TMP/"netta")
    p.add_argument("--output",type=Path,default=TMP/"byol/published_npc")
    p.add_argument("--human-clean",type=Path,default=Path("/private/tmp/gv-local-simclr-20261211/human/clean.npy"))
    args=p.parse_args()
    assert 1<=args.episodes<=14
    mains(args)
